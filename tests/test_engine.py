import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
WINDOWS = os.name == "nt"
EXE = ".exe" if WINDOWS else ""
ENGINE = ROOT / "build" / f"blyat-engine{EXE}"
QUOTE = ROOT / "build" / f"quote-test{EXE}"
FORK = ROOT / "tools" / "blyat.py"
ASSETS = (
    "Qwen4-35B-A3B-Compact.strata",
    "Qwen4-35B-A3B-PLE-Q4.gguf",
    "Qwen4-35B-A3B-MTP.strata",
    "ckpt_best_alesha_v3.safetensors",
    "ckpt_best_alesha_v3.json",
)

# Protocol fixture. Spec=3 deliberately changes the output so the tuner has to reject it.
BACKEND = """#!/usr/bin/env python3
import sys
args = sys.argv[1:]
def value(key):
    return args[args.index(key) + 1]
spec = int(value("--spec")) if "--spec" in args else 0
print(f"INFO vocab=100 spec={'mtp' if spec else 'off'}", flush=True)
print(f"READY {value('--max-ctx')} stop", flush=True)
for line in sys.stdin:
    if line.strip() == "QUIT":
        break
    _, count, *options, ids = line.split()
    count = int(count)
    prompt = len(ids.split(","))
    for _ in range(count):
        print("T 4" if spec == 3 else "T 5")
    print(f"DONE {count} {prompt} 10 {100 - spec * 20} length {spec} {spec} 0 0 0", flush=True)
"""


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.assets = self.base / "models with spaces"
        self.assets.mkdir()
        if WINDOWS:
            # CreateProcess cannot run a script with a shebang; a batch file forwards to Python.
            (self.base / "fake_backend.py").write_text(BACKEND)
            self.backend = self.base / "fake backend.cmd"
            self.backend.write_text(f'@"{sys.executable}" "%~dp0fake_backend.py" %*\r\n')
        else:
            self.backend = self.base / "fake backend"
            self.backend.write_text(BACKEND)
            self.backend.chmod(0o755)
        self.backend_options = ["--assets", str(self.assets), "--backend", str(self.backend)]
        for name in (*ASSETS, "Qwen4-35B-A3B-Ultra.strata", "Qwen4-35B-A3B-PLE-Q8_0.gguf"):
            (self.assets / name).write_bytes(b"fixture")

    def invoke(self, program, *args):
        return subprocess.run(
            [str(arg) for arg in (*program, *args)], text=True, capture_output=True,
            timeout=15, env={**os.environ, "LC_ALL": "C"},
        )

    def plan(self, *options):
        result = self.invoke([ENGINE], "plan", *self.backend_options, *options)
        self.assertEqual(result.returncode, 0, result.stderr)
        argv = result.stdout.splitlines()
        self.assertEqual(argv[:3], [str(self.backend), "--serve", "--blyat-lean"])
        flags = {"--blyat-mtp-experts-host", "--blyat-head-host", "--blyat-resident"}
        pairs = [arg for arg in argv[3:] if arg not in flags]
        return {**dict(zip(pairs[::2], pairs[1::2])), **dict.fromkeys(flags.intersection(argv), True)}

    def test_quality_is_default_and_disables_ssd_weight_streaming(self):
        plan = self.plan()
        self.assertTrue(plan["--model"].endswith("-Ultra.strata"))
        self.assertTrue(plan["--ple-gguf"].endswith("PLE-Q8_0.gguf"))
        self.assertEqual(plan["--kv"], "fp16")
        self.assertEqual(plan["--elastic"], "off")
        self.assertEqual(plan["--loop-mtp"], "on")
        self.assertTrue(plan["--blyat-resident"])
        self.assertNotIn("--ram-budget-mib", plan)

    def test_3gb_keeps_drafter_experts_in_host_ram(self):
        plan = self.plan("--profile", "3gb")
        self.assertEqual(plan["--max-ctx"], "1024")
        self.assertEqual(plan["--ram-budget-mib"], "3584")
        self.assertEqual(plan["--vram-budget"], "0.0000000000")
        self.assertTrue(plan["--blyat-mtp-experts-host"])
        self.assertNotIn("--blyat-head-host", plan)
        self.assertTrue(self.plan("--profile", "3gb", "--head-host", "on")["--blyat-head-host"])

    def test_tiny_keeps_all_four_components_and_caps_experts(self):
        plan = self.plan("--profile", "tiny")
        for flag, name in zip(("--model", "--ple-gguf", "--mtp", "--loop-adapter"), ASSETS):
            self.assertEqual(plan[flag], str(self.assets / name))
        self.assertEqual(plan["--vram-budget"], "0.0000000000")
        self.assertEqual(plan["--ram-budget-mib"], "1")
        self.assertEqual(plan["--blyat-ple-rows"], "0")
        self.assertEqual(plan["--loop-mtp"], "on")

    def test_overrides_apply_regardless_of_profile_order(self):
        override = self.plan("--chunk", "16", "--vram-mib", "1", "--profile", "fast")
        self.assertEqual(override["--chunk"], "16")
        self.assertEqual(override["--vram-budget"], "0.0009765625")
        self.assertNotIn("--vram-budget", self.plan("--profile", "fast"))

    def test_laptop_streams_compact_from_ssd_for_16gb_ram_3gb_vram(self):
        plan = self.plan("--profile", "laptop", "--ram-mib", "6144")
        self.assertTrue(plan["--model"].endswith("-Compact.strata"))
        self.assertTrue(plan["--ple-gguf"].endswith("PLE-Q4.gguf"))
        self.assertEqual(plan["--elastic"], "on")
        self.assertEqual(plan["--ram-budget-mib"], "6144")
        self.assertEqual(plan["--vram-budget"], "0.0000000000")
        self.assertEqual(plan["--max-ctx"], "8192")
        self.assertEqual(plan["--kv"], "int8")
        self.assertEqual(plan["--embed-host"], "on")
        self.assertEqual(plan["--blyat-ple-rows"], "1048576")
        self.assertEqual(plan["--loop-passes"], "3")
        self.assertEqual(plan["--spec"], "2")
        self.assertTrue(plan["--blyat-mtp-experts-host"])
        self.assertNotIn("--blyat-resident", plan)

    @unittest.skipIf(WINDOWS, "the available-memory override is a Linux test hook")
    def test_laptop_auto_ram_leaves_headroom_and_is_clamped(self):
        for available, expected in ((10240, "6144"), (4096, "1024"), (65536, "8448")):
            with self.subTest(available=available):
                result = subprocess.run(
                    [str(ENGINE), "plan", *self.backend_options, "--profile", "laptop"],
                    text=True, capture_output=True, timeout=15,
                    env={**os.environ, "BLYAT_AVAILABLE_MIB": str(available)},
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                argv = result.stdout.splitlines()
                self.assertEqual(argv[argv.index("--ram-budget-mib") + 1], expected)

    def test_quality_rejects_auto_ram(self):
        result = self.invoke([ENGINE], "plan", *self.backend_options, "--ram-mib", "auto")
        self.assertEqual(result.returncode, 2)
        self.assertIn("SSD streaming option", result.stderr)

    def test_run_forwards_protocol_through_launcher(self):
        script = [sys.executable, FORK]
        result = self.invoke(script, "chat", "--ids", "12,13", "--tokens", 3, "--",
                             *self.backend_options, "--profile", "laptop", "--ram-mib", "2048")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["ids"], [5, 5, 5])

    def test_numeric_validation(self):
        for options in (
            ["--passes", "4"], ["--ram-mib", "0"], ["--vram-mib", "-1"],
            ["--chunk", "4junk"], ["--context", "64", "--kv-initial", "128"],
            ["--context"],
        ):
            with self.subTest(options=options):
                result = self.invoke([ENGINE], "plan", *self.backend_options, *options)
                self.assertEqual(result.returncode, 2)
                self.assertIn("blyat-engine:", result.stderr)

    def test_requires_adapter_sidecar(self):
        (self.assets / ASSETS[-1]).unlink()
        result = self.invoke([ENGINE], "run", *self.backend_options)
        self.assertEqual(result.returncode, 2)
        self.assertIn(ASSETS[-1], result.stderr)

    def test_mtp_off_does_not_require_draft_file(self):
        (self.assets / ASSETS[2]).unlink()
        script = [sys.executable, FORK]
        result = self.invoke(script, "chat", "--ids", "12,13", "--tokens", 4, "--",
                             *self.backend_options, "--spec", 0)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["ids"], [5, 5, 5, 5])

    def test_context_limit_includes_completion(self):
        result = self.invoke([sys.executable, FORK], "chat", "--ids", "12,13", "--tokens", 64,
                             "--", *self.backend_options, "--context", 64)
        self.assertEqual(result.returncode, 1)
        self.assertIn("need 67 cells", result.stderr)

    def test_tuner_excludes_faster_candidate_with_different_tokens(self):
        prompts = self.base / "prompts.ids"
        prompts.write_text("1 2\n4,9\n")
        result = self.invoke([sys.executable, FORK], "tune", "--prompts", prompts, "--tokens", 4,
                             "--runs", 1, "--", *self.backend_options)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["fastest"]["options"], ["--spec", "2"])
        self.assertFalse(report["candidates"][2]["greedy_parity"])
        self.assertIsNone(report["fastest"]["sampled_vram_mib"])

    def test_tuner_refuses_unmeasured_vram_against_limit(self):
        prompts = self.base / "prompts.ids"
        prompts.write_text("1 2\n")
        result = self.invoke([sys.executable, FORK], "tune", "--prompts", prompts, "--tokens", 4,
                             "--runs", 1, "--spec", 1, "--vram-limit-mib", 4096, "--",
                             *self.backend_options)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIsNone(json.loads(result.stdout)["fastest"])


def parse_windows_command_line(line):
    """Split a command line the way CommandLineToArgvW and the Microsoft C runtime do."""
    args, i, n = [], 0, len(line)
    while True:
        while i < n and line[i] in " \t":
            i += 1
        if i >= n:
            return args
        current, quoted = [], False
        while i < n and (quoted or line[i] not in " \t"):
            slashes = 0
            while i < n and line[i] == "\\":
                slashes += 1
                i += 1
            if i < n and line[i] == '"':
                current.append("\\" * (slashes // 2))
                if slashes % 2:
                    current.append('"')
                elif quoted and i + 1 < n and line[i + 1] == '"':
                    current.append('"')
                    i += 1
                else:
                    quoted = not quoted
                i += 1
            else:
                current.append("\\" * slashes)
                if i < n and (quoted or line[i] not in " \t"):
                    current.append(line[i])
                    i += 1
        args.append("".join(current))


class QuoteTests(unittest.TestCase):
    def roundtrip(self, args):
        result = subprocess.run([str(QUOTE)], input="".join(f"{arg}\n" for arg in args).encode(),
                                capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(parse_windows_command_line(result.stdout.decode()), args)

    def test_known_cases(self):
        self.roundtrip([r"C:\models with spaces\Qwen4-35B-A3B-Compact.strata", "--eos", "248046,248044",
                        "", 'a"b', "x y\\", "trailing\\", '\\"', "tab\there", r"\\server\share\a b"])

    def test_random_arguments(self):
        rng = random.Random(1)
        alphabet = 'ab \t\\"'
        for _ in range(300):
            args = ["".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 9)))
                    for _ in range(rng.randrange(1, 6))]
            with self.subTest(args=args):
                self.roundtrip(args)


if __name__ == "__main__":
    unittest.main()
