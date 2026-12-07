#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>
#include <io.h>
#ifdef _MSC_VER
#pragma comment(lib, "shell32.lib")
#endif
#else
#include <unistd.h>
#endif

#define BLYAT_PATH 4096
#ifdef _WIN32
#define SEPARATOR "\\"
#else
#define SEPARATOR "/"
#endif
#if defined(_MSC_VER)
#define NORETURN __declspec(noreturn)
#else
#define NORETURN _Noreturn
#endif
#define RAM_AUTO (-1)
#define MIB (1024ULL * 1024ULL)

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
// 16 GB of system RAM and a 3 GB card. The 2.6 GiB Compact trunk goes to the card with the token
// embedding in host RAM; experts are pinned in host RAM up to what the machine has free, and the
// rest stream from the SSD. The Q4 Engram table is read from the SSD through a 1M-row cache (~95 MB).
static const Config laptop = {
    .context = 8192, .chunk = 64, .ram_mib = RAM_AUTO, .vram_mib = 0, .reserve_mib = 384,
    .kv_initial = 1024, .ring = 256, .ple_rows = 1048576, .passes = 3, .spec = 2,
    .kv = "int8", .embed = "on", .mtp_experts_host = 1,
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

// --ram-mib auto: free RAM at launch less this headroom, which covers the host embedding, the SSD ring,
// the Engram row cache, CUDA's host allocations, and file cache for the streamed experts and Engram rows.
static const int auto_headroom_mib = 4096;
static const int auto_floor_mib = 1024;
static const int auto_ceiling_mib = 8448;  // every Compact expert (8.2 GiB) fits under this

static const char *const kv_choices[] = {"q4_0", "k8v4", "int8", "fp16", NULL};
static const char *const switch_choices[] = {"on", "off", NULL};
static const char *const embed_choices[] = {"on", "off", "auto", NULL};

static void usage(FILE *out) {
    fputs("Usage: blyat-engine run|plan --assets DIR [options]\n"
          "       blyat-engine --help\n\n"
          "  --profile quality|laptop|3gb|tiny|balanced|fast  Policy defaults (default quality)\n"
          "  --backend PATH                 Patched Q4 Lite binary (default strata-q4-lite)\n"
          "  --context N                    Context limit in tokens (64..262144)\n"
          "  --chunk N                      Prompt microbatch (4..4096)\n"
          "  --kv q4_0|k8v4|int8|fp16       Target KV cache format\n"
          "  --kv-initial N                 Initially mapped KV cells (1..context)\n"
          "  --ram-mib N|auto               Expert host placement target (minimum 1); auto uses free RAM\n"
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

NORETURN static void fail(const char *name, const char *why) {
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
}

static Config profile(const char *name) {
    if (!strcmp(name, "quality")) return quality;
    if (!strcmp(name, "laptop")) return laptop;
    if (!strcmp(name, "3gb")) return target3gb;
    if (!strcmp(name, "tiny")) return tiny;
    if (!strcmp(name, "balanced")) return balanced;
    if (!strcmp(name, "fast")) return fast;
    fail("--profile", "expected quality, laptop, 3gb, tiny, balanced, or fast");
}

// Available physical memory in bytes, or zero when the platform does not report it.
static unsigned long long available_ram(void) {
    const char *override = getenv("BLYAT_AVAILABLE_MIB");  // tests
    if (override && *override) return strtoull(override, NULL, 10) * MIB;
#ifdef _WIN32
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    return GlobalMemoryStatusEx(&status) ? status.ullAvailPhys : 0;
#else
    FILE *meminfo = fopen("/proc/meminfo", "r");
    if (!meminfo) return 0;
    char line[256];
    unsigned long long kib = 0;
    while (fgets(line, sizeof(line), meminfo))
        if (sscanf(line, "MemAvailable: %llu kB", &kib) == 1) break;
    fclose(meminfo);
    return kib * 1024ULL;
#endif
}

static int auto_ram_mib(void) {
    const unsigned long long available = available_ram() / MIB;
    if (!available) fail("--ram-mib auto", "cannot read available memory; pass a number of MiB");
    if (available <= (unsigned long long)auto_headroom_mib + auto_floor_mib) return auto_floor_mib;
    const unsigned long long mib = available - auto_headroom_mib;
    return mib > (unsigned long long)auto_ceiling_mib ? auto_ceiling_mib : (int)mib;
}

#ifdef _WIN32
static wchar_t *widen(const char *s) {
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, -1, NULL, 0);
    if (n <= 0) fail(s, "invalid UTF-8");
    wchar_t *w = malloc((size_t)n * sizeof(*w));
    if (!w) fail("memory", "out of memory");
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, -1, w, n);
    return w;
}

static char *narrow(const wchar_t *w) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, NULL, 0, NULL, NULL);
    if (n <= 0) fail("argv", "cannot convert an argument to UTF-8");
    char *s = malloc((size_t)n);
    if (!s) fail("memory", "out of memory");
    WideCharToMultiByte(CP_UTF8, 0, w, -1, s, n, NULL, NULL);
    return s;
}

// Windows passes argv in the ANSI code page; read the UTF-16 command line so any path survives.
static char **utf8_argv(int *argc) {
    LPWSTR *wide = CommandLineToArgvW(GetCommandLineW(), argc);
    if (!wide) fail("argv", "cannot read the command line");
    char **argv = calloc((size_t)*argc + 1, sizeof(*argv));
    if (!argv) fail("memory", "out of memory");
    for (int i = 0; i < *argc; ++i) argv[i] = narrow(wide[i]);
    LocalFree(wide);
    return argv;
}
#endif

static void asset_path(char out[BLYAT_PATH], const char *dir, const char *name, int check) {
    const size_t len = strlen(dir);
    const int joined = len && strchr("/\\", dir[len - 1]);  // "C:\\" or "/" already end in one
    const int n = snprintf(out, BLYAT_PATH, joined ? "%s%s" : "%s" SEPARATOR "%s", dir, name);
    if (n < 0 || n >= BLYAT_PATH) fail(name, "path is too long");
    if (!check) return;
#ifdef _WIN32
    wchar_t *path = widen(out);
    struct _stat64 st;
    const int bad = _wstat64(path, &st) || !(st.st_mode & _S_IFREG) || st.st_size <= 0 || _waccess(path, 4);
    free(path);
#else
    struct stat st;
    const int bad = stat(out, &st) || !S_ISREG(st.st_mode) || st.st_size <= 0 || access(out, R_OK);
#endif
    if (bad) fail(out, "expected a readable, nonempty model artifact; see tools/assets.py");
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

#if defined(_WIN32) || defined(BLYAT_NO_MAIN)
// Append one argument using the quoting rules of CommandLineToArgvW and the Microsoft C runtime.
// Returns the number of bytes the quoted form needs; writes only while it fits in `cap`.
static size_t quote_arg(char *out, size_t cap, size_t len, const char *arg) {
#define PUT(ch) do { if (len < cap) out[len] = (ch); ++len; } while (0)
    if (*arg && !strpbrk(arg, " \t\n\v\"")) {
        for (; *arg; ++arg) PUT(*arg);
        return len;
    }
    PUT('"');
    for (;;) {
        size_t slashes = 0;
        while (*arg == '\\') { ++arg; ++slashes; }
        if (!*arg) {
            for (size_t i = 0; i < slashes * 2; ++i) PUT('\\');
            break;
        }
        if (*arg == '"') {
            for (size_t i = 0; i < slashes * 2 + 1; ++i) PUT('\\');
        } else {
            for (size_t i = 0; i < slashes; ++i) PUT('\\');
        }
        const char ch = *arg++;  // outside PUT, which skips its argument when sizing
        PUT(ch);
    }
    PUT('"');
    return len;
#undef PUT
}

// Build a Windows command line. The caller frees the result.
static char *command_line(char *const *argv, size_t argc) {
    size_t need = 1;  // the terminator
    for (size_t i = 0; i < argc; ++i) need = quote_arg(NULL, 0, need + (i > 0), argv[i]);
    char *line = malloc(need);
    if (!line) fail("memory", "out of memory");
    size_t len = 0;
    for (size_t i = 0; i < argc; ++i) {
        if (i) line[len++] = ' ';
        len = quote_arg(line, need, len, argv[i]);
    }
    if (len >= need) fail("argv", "command line sizing error");
    line[len] = '\0';
    return line;
}
#endif

#ifdef _WIN32
// Windows has no exec. Run the backend as a child on the same standard handles and in a job that
// ends it if this launcher is killed, so a timed-out tuner never leaves a model holding the GPU.
static int launch(Command *cmd, int no_pack) {
    if (no_pack && _putenv_s("STRATA_Q4_NO_PACK", "1")) fail("_putenv_s", strerror(errno));
    char *line = command_line(cmd->argv, cmd->argc);
    wchar_t *wide = widen(line);
    free(line);

    HANDLE job = CreateJobObjectW(NULL, NULL);
    if (job) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits;
        memset(&limits, 0, sizeof(limits));
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof(limits));
    }
    STARTUPINFOW startup;
    memset(&startup, 0, sizeof(startup));
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    startup.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
    startup.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    PROCESS_INFORMATION child;
    if (!CreateProcessW(NULL, wide, NULL, NULL, TRUE, CREATE_SUSPENDED, NULL, NULL, &startup, &child)) {
        fprintf(stderr, "blyat-engine: %s: cannot start the backend (Windows error %lu)\n",
                cmd->argv[0], (unsigned long)GetLastError());
        free(wide);
        return 127;
    }
    free(wide);
    if (job) AssignProcessToJobObject(job, child.hProcess);  // best effort inside an existing job
    ResumeThread(child.hThread);
    CloseHandle(child.hThread);
    WaitForSingleObject(child.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(child.hProcess, &code);
    CloseHandle(child.hProcess);
    return (int)code;
}
#else
static int launch(Command *cmd, int no_pack) {
    if (no_pack && setenv("STRATA_Q4_NO_PACK", "1", 1)) fail("setenv", strerror(errno));
    execvp(cmd->argv[0], cmd->argv);
    perror(cmd->argv[0]);
    return 127;
}
#endif

#ifndef BLYAT_NO_MAIN
int main(int argc, char **argv) {
#ifdef _WIN32
    argv = utf8_argv(&argc);
#endif
    if (argc == 2 && !strcmp(argv[1], "--help")) { usage(stdout); return 0; }
    if (argc == 2 && !strcmp(argv[1], "--version")) { puts("blyat-engine 0.3.0"); return 0; }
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
        else if (!strcmp(opt, "--ram-mib")) c.ram_mib = !strcmp(val, "auto") ? RAM_AUTO : integer(opt, val, 1, 1048576);
        else if (!strcmp(opt, "--vram-mib")) c.vram_mib = !strcmp(val, "auto") ? -1 : integer(opt, val, 0, 1048576);
        else if (!strcmp(opt, "--reserve-mib")) c.reserve_mib = integer(opt, val, 0, 65536);
        else if (!strcmp(opt, "--kv-initial")) { c.kv_initial = integer(opt, val, 1, 262144); initial_overridden = 1; }
        else if (!strcmp(opt, "--ring")) c.ring = integer(opt, val, 0, 2048);
        else if (!strcmp(opt, "--ple-rows")) c.ple_rows = integer(opt, val, 0, 1048576);
        else if (!strcmp(opt, "--passes")) c.passes = integer(opt, val, 2, 3);
        else if (!strcmp(opt, "--spec")) c.spec = integer(opt, val, 0, 3);
        else if (!strcmp(opt, "--device")) c.device = integer(opt, val, 0, 255);
        else if (!strcmp(opt, "--kv")) c.kv = choice(opt, val, kv_choices);
        else if (!strcmp(opt, "--mtp-experts-host")) c.mtp_experts_host = !strcmp(choice(opt, val, switch_choices), "on");
        else if (!strcmp(opt, "--head-host")) c.head_host = !strcmp(choice(opt, val, switch_choices), "on");
        else if (!strcmp(opt, "--embed")) c.embed = choice(opt, val, embed_choices);
        else fail(opt, "unknown option");
    }
    if (!dir || !*dir) fail("--assets", "missing directory");
    if (!*backend) fail("--backend", "empty executable");
    if (c.kv_initial > c.context) {
        if (initial_overridden) fail("--kv-initial", "exceeds context");
        c.kv_initial = c.context;
    }
    if (c.chunk > c.context) c.chunk = c.context;
    if (!c.resident && c.ram_mib == RAM_AUTO) c.ram_mib = auto_ram_mib();

    char model[BLYAT_PATH], ple[BLYAT_PATH], loop[BLYAT_PATH], sidecar[BLYAT_PATH], mtp[BLYAT_PATH], expert_gib[64];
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
    fflush(stdout);
    // Keep optional packed copies inside the policy by disabling them when experts have an explicit cap.
    return launch(&cmd, c.vram_mib >= 0);
}
#endif
