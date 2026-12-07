#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    int context, chunk, ram_mib, vram_mib, reserve_mib;
    int kv_initial, ring, ple_rows, passes, spec, device;
    const char *kv, *embed;
    int mtp_experts_host, head_host, resident;
} Config;

static const Config quality = {
    .context = 1024, .chunk = 16, .vram_mib = 0, .reserve_mib = 384,
    .passes = 3, .spec = 2, .kv = "fp16", .embed = "on",
    .mtp_experts_host = 1, .head_host = 1, .resident = 1,
};
static const Config target3gb = {
    .context = 1024, .chunk = 16, .ram_mib = 3584, .vram_mib = 0, .reserve_mib = 384,
    .kv_initial = 512, .ring = 256, .ple_rows = 4096, .passes = 2, .spec = 1,
    .kv = "q4_0", .embed = "on", .mtp_experts_host = 1,
};
static const Config tiny = {
    .context = 512, .chunk = 8, .ram_mib = 1, .vram_mib = 0, .reserve_mib = 384,
    .kv_initial = 128, .passes = 2, .spec = 1,
    .kv = "q4_0", .embed = "on", .mtp_experts_host = 1,
};
static const Config balanced = {
    .context = 4096, .chunk = 64, .ram_mib = 768, .vram_mib = -1, .reserve_mib = 640,
    .kv_initial = 512, .ring = 256, .ple_rows = 16384, .passes = 2, .spec = 2,
    .kv = "int8", .embed = "auto",
};
static const Config fast = {
    .context = 4096, .chunk = 256, .ram_mib = 3072, .vram_mib = -1, .reserve_mib = 640,
    .kv_initial = 4096, .ring = 1024, .ple_rows = 131072, .passes = 2, .spec = 2,
    .kv = "int8", .embed = "auto",
};

static void usage(FILE *out) {
    fputs("Usage: blyat-engine run|plan --assets DIR [options]\n"
          "       blyat-engine --help\n\n"
          "  --profile quality|3gb|tiny|balanced|fast  Policy defaults (default quality)\n"
          "  --backend PATH                 Patched Q4 Lite binary (default strata-q4-lite)\n"
          "  --context N                    Context limit in tokens (64..262144)\n"
          "  --chunk N                      Prompt microbatch (4..4096)\n"
          "  --kv q4_0|k8v4|int8|fp16       Target KV cache format\n"
          "  --kv-initial N                 Initially mapped KV cells (1..context)\n"
          "  --ram-mib N                    Expert host placement target (minimum 1)\n"
          "  --vram-mib N|auto              Expert VRAM cap, zero keeps experts off the GPU tier\n"
          "  --reserve-mib N                VRAM headroom when placing experts\n"
          "  --ring N                       SSD expert slots, zero chooses a batch-sized ring\n"
          "  --ple-rows N                   Direct SSD Engram cache rows, zero disables it\n"
          "  --embed on|off|auto            Store target token embeddings in pinned host RAM\n"
          "  --mtp-experts-host on|off      Keep drafter experts in pinned host RAM\n"
          "  --head-host on|off             Put the output projection in host RAM (slower)\n"
          "  --passes 2|3                   Titus adapter core passes\n"
          "  --spec 0|1|2|3                 MTP drafts per round, zero disables drafter\n"
          "  --device N                     CUDA/HIP device index\n\n"
          "Run speaks the Q4 Lite token protocol over stdin/stdout.\n"
          "Plan prints the backend argv, one argument per line.\n", out);
}

static void fail(const char *name, const char *why) {
    fprintf(stderr, "blyat-engine: %s: %s\n", name, why);
    exit(2);
}

static int integer(const char *flag, const char *s, int lo, int hi) {
    char *end;
    errno = 0;
    const long value = strtol(s, &end, 10);
    if (s[0] < '0' || s[0] > '9' || *end || errno || value < lo || value > hi)
        fail(flag, "expected an integer in the documented range");
    return (int)value;
}

static const char *choice(const char *flag, const char *s, const char *const *choices) {
    for (; *choices; ++choices)
        if (!strcmp(s, *choices)) return s;
    fail(flag, "unknown value");
    return NULL;
}

static Config profile(const char *name) {
    if (!strcmp(name, "quality")) return quality;
    if (!strcmp(name, "3gb")) return target3gb;
    if (!strcmp(name, "tiny")) return tiny;
    if (!strcmp(name, "balanced")) return balanced;
    if (!strcmp(name, "fast")) return fast;
    fail("--profile", "expected quality, 3gb, tiny, balanced, or fast");
    return tiny;
}

static void asset_path(char out[PATH_MAX], const char *dir, const char *name, int check) {
    const int n = snprintf(out, PATH_MAX, "%s/%s", dir, name);
    if (n < 0 || n >= PATH_MAX) fail(name, "path is too long");
    if (check) {
        struct stat st;
        if (stat(out, &st) || !S_ISREG(st.st_mode) || st.st_size <= 0 || access(out, R_OK))
            fail(out, "expected a readable, nonempty model artifact; see tools/assets.sh");
    }
}

typedef struct {
    char *argv[48];
    char numbers[14][32];
    size_t argc, numeric;
} Command;

static void add(Command *cmd, const char *arg) {
    if (cmd->argc + 1 >= sizeof(cmd->argv) / sizeof(*cmd->argv))
        fail("argv", "argument capacity exhausted");
    cmd->argv[cmd->argc++] = (char *)arg;
}

static void pair(Command *cmd, const char *flag, const char *value) {
    add(cmd, flag);
    add(cmd, value);
}

static void number(Command *cmd, const char *flag, int value) {
    if (cmd->numeric == sizeof(cmd->numbers) / sizeof(*cmd->numbers))
        fail("argv", "numeric argument capacity exhausted");
    char *buf = cmd->numbers[cmd->numeric++];
    snprintf(buf, sizeof(cmd->numbers[0]), "%d", value);
    pair(cmd, flag, buf);
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--help")) { usage(stdout); return 0; }
    if (argc == 2 && !strcmp(argv[1], "--version")) { puts("blyat-engine 0.2.0"); return 0; }
    if (argc < 2) { usage(stderr); return 2; }
    const int check = !strcmp(argv[1], "run");
    if (!check && strcmp(argv[1], "plan")) fail(argv[1], "expected run or plan");

    Config c = quality;
    const char *dir = NULL, *backend = "strata-q4-lite";
    if ((argc - 2) % 2) fail(argv[argc - 1], "missing option value");
    for (int i = 2; i < argc; i += 2)
        if (!strcmp(argv[i], "--profile")) c = profile(argv[i + 1]);

    int initial_overridden = 0;
    for (int i = 2; i < argc; i += 2) {
        const char *opt = argv[i], *val = argv[i + 1];
        if (!strcmp(opt, "--profile")) continue;
        if (c.resident && (!strcmp(opt, "--ram-mib") || !strcmp(opt, "--ring") ||
                           !strcmp(opt, "--ple-rows") || !strcmp(opt, "--kv-initial")))
            fail(opt, "an SSD streaming option; quality loads all weights into RAM or VRAM");
        if (!strcmp(opt, "--assets")) dir = val;
        else if (!strcmp(opt, "--backend")) backend = val;
        else if (!strcmp(opt, "--context")) c.context = integer(opt, val, 64, 262144);
        else if (!strcmp(opt, "--chunk")) c.chunk = integer(opt, val, 4, 4096);
        else if (!strcmp(opt, "--ram-mib")) c.ram_mib = integer(opt, val, 1, 1048576);
        else if (!strcmp(opt, "--vram-mib")) c.vram_mib = !strcmp(val, "auto") ? -1 : integer(opt, val, 0, 1048576);
        else if (!strcmp(opt, "--reserve-mib")) c.reserve_mib = integer(opt, val, 0, 65536);
        else if (!strcmp(opt, "--kv-initial")) { c.kv_initial = integer(opt, val, 1, 262144); initial_overridden = 1; }
        else if (!strcmp(opt, "--ring")) c.ring = integer(opt, val, 0, 2048);
        else if (!strcmp(opt, "--ple-rows")) c.ple_rows = integer(opt, val, 0, 1048576);
        else if (!strcmp(opt, "--passes")) c.passes = integer(opt, val, 2, 3);
        else if (!strcmp(opt, "--spec")) c.spec = integer(opt, val, 0, 3);
        else if (!strcmp(opt, "--device")) c.device = integer(opt, val, 0, 255);
        else if (!strcmp(opt, "--kv")) c.kv = choice(opt, val, (const char *[]){"q4_0", "k8v4", "int8", "fp16", NULL});
        else if (!strcmp(opt, "--mtp-experts-host")) c.mtp_experts_host = !strcmp(choice(opt, val, (const char *[]){"on", "off", NULL}), "on");
        else if (!strcmp(opt, "--head-host")) c.head_host = !strcmp(choice(opt, val, (const char *[]){"on", "off", NULL}), "on");
        else if (!strcmp(opt, "--embed")) c.embed = choice(opt, val, (const char *[]){"on", "off", "auto", NULL});
        else fail(opt, "unknown option");
    }
    if (!dir || !*dir) fail("--assets", "missing directory");
    if (!*backend) fail("--backend", "empty executable");
    if (c.kv_initial > c.context) {
        if (initial_overridden) fail("--kv-initial", "exceeds context");
        c.kv_initial = c.context;
    }
    if (c.chunk > c.context) c.chunk = c.context;

    char model[PATH_MAX], ple[PATH_MAX], loop[PATH_MAX], sidecar[PATH_MAX], mtp[PATH_MAX], expert_gib[64];
    asset_path(model, dir, c.resident ? "Qwen4-35B-A3B-Ultra.strata" : "Qwen4-35B-A3B-Compact.strata", check);
    asset_path(ple, dir, c.resident ? "Qwen4-35B-A3B-PLE-Q8_0.gguf" : "Qwen4-35B-A3B-PLE-Q4.gguf", check);
    asset_path(loop, dir, "ckpt_best_alesha_v3.safetensors", check);
    asset_path(sidecar, dir, "ckpt_best_alesha_v3.json", check);
    if (c.spec) asset_path(mtp, dir, "Qwen4-35B-A3B-MTP.strata", check);

    Command cmd = {0};
    add(&cmd, backend);
    add(&cmd, "--serve");
    add(&cmd, "--blyat-lean");
    pair(&cmd, "--model", model);
    pair(&cmd, "--ple-gguf", ple);
    pair(&cmd, "--loop-adapter", loop);
    number(&cmd, "--loop-passes", c.passes);
    pair(&cmd, "--loop-mtp", c.spec ? "on" : "off");
    if (c.spec) {
        pair(&cmd, "--mtp", mtp);
        number(&cmd, "--spec", c.spec);
    }
    number(&cmd, "--max-ctx", c.context);
    number(&cmd, "--chunk", c.chunk);
    pair(&cmd, "--kv", c.kv);
    pair(&cmd, "--elastic", c.resident ? "off" : "on");
    number(&cmd, "--vram-reserve", c.reserve_mib);
    if (!c.resident) {
        number(&cmd, "--kv-init-cells", c.kv_initial);
        number(&cmd, "--ram-budget-mib", c.ram_mib);
        number(&cmd, "--ring-slots", c.ring);
        number(&cmd, "--blyat-ple-rows", c.ple_rows);
    }
    number(&cmd, "--device", c.device);
    pair(&cmd, "--embed-host", c.embed);
    pair(&cmd, "--eos", "248046,248044");
    if (c.vram_mib >= 0) {
        // MiB / 1024 has at most ten decimal digits; avoid rounding across a VMM boundary.
        snprintf(expert_gib, sizeof(expert_gib), "%.10f", c.vram_mib / 1024.0);
        pair(&cmd, "--vram-budget", expert_gib);
    }

    if (c.spec && c.mtp_experts_host) add(&cmd, "--blyat-mtp-experts-host");
    if (c.head_host) add(&cmd, "--blyat-head-host");
    if (c.resident) add(&cmd, "--blyat-resident");

    if (!check) {
        for (size_t i = 0; i < cmd.argc; ++i) puts(cmd.argv[i]);
        return 0;
    }

    // Keep optional packed copies inside the policy by disabling them when experts have an explicit cap.
    if (c.vram_mib >= 0 && setenv("STRATA_Q4_NO_PACK", "1", 1))
        fail("setenv", strerror(errno));
    execvp(backend, cmd.argv);
    perror(backend);
    return 127;
}
