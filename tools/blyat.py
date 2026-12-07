#!/usr/bin/env python3
"""Text and benchmarking clients for the local Blyat token protocol."""

import argparse
import json
import math
import os
from pathlib import Path
import queue
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time

try:
    import psutil  # optional; the only memory source on Windows
except ImportError:
    psutil = None


ROOT = Path(__file__).resolve().parents[1]
WINDOWS = os.name == "nt"
ENGINE = ROOT / "build" / ("blyat-engine.exe" if WINDOWS else "blyat-engine")


class Session:
    def __init__(self, command, timeout, measure=False):
        self.command = command
        self.timeout = timeout
        self.measure = measure
        self.smi = shutil.which("nvidia-smi") if measure else None
        self.next_sample = 0.0
        self.rss = self.vram = None
        self.buffer = bytearray()
        self.chunks = queue.Queue()
        self.context = self.vocab = 0
        self.mtp = False

    def __enter__(self):
        self.log = tempfile.TemporaryFile()
        self.process = None
        try:
            self.process = subprocess.Popen(
                self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log
            )
            # Windows cannot select() on pipes, so one thread reads and hands chunks over a queue.
            threading.Thread(target=self.pump, daemon=True).start()
            started = time.monotonic()
            for line in self.lines(started + self.timeout):
                fields = line.split()
                if fields[0] == "INFO":
                    info = dict(word.split("=", 1) for word in fields[1:] if "=" in word)
                    self.vocab = int(info["vocab"])
                    self.mtp = info.get("spec") == "mtp"
                elif fields[0] == "READY" and self.vocab:
                    self.context = int(fields[1])
                    self.startup = time.monotonic() - started
                    return self
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise

    def pump(self):
        stream = self.process.stdout
        try:
            while part := os.read(stream.fileno(), 65536):
                self.chunks.put(part)
        except (OSError, ValueError):
            pass
        self.chunks.put(b"")

    def __exit__(self, *_):
        try:
            if self.process is not None:
                try:
                    if self.process.poll() is None:
                        try:
                            self.process.stdin.write(b"QUIT\n")
                            self.process.stdin.flush()
                        except BrokenPipeError:
                            pass
                        try:
                            self.process.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            self.process.kill()
                            self.process.wait()
                finally:
                    for stream in (self.process.stdin, self.process.stdout):
                        try:
                            stream.close()
                        except BrokenPipeError:
                            pass
        finally:
            self.log.close()

    def error(self, message):
        end = self.log.seek(0, os.SEEK_END)
        self.log.seek(max(0, end - 4096))
        excerpt = self.log.read().decode(errors="replace").strip()
        return RuntimeError(f"{message}\n{excerpt}" if excerpt else message)

    def sample_memory(self):
        now = time.monotonic()
        if not self.measure or now < self.next_sample:
            return
        self.next_sample = now + 0.5
        proc = Path("/proc") / str(self.process.pid)
        pids = {self.process.pid}
        if proc.is_dir():
            try:
                for line in (proc / "status").read_text().splitlines():
                    if line.startswith("VmHWM:"):
                        self.rss = max(self.rss or 0, int(line.split()[1]) / 1024)
                        break
            except FileNotFoundError:
                return
        elif psutil is not None:
            # On Windows the launcher runs the backend as a child. The sum of per-process peaks
            # can only overstate the peak of the tree, which keeps the RSS limit conservative.
            try:
                root = psutil.Process(self.process.pid)
                tree = [root, *root.children(recursive=True)]
                peak = 0
                for member in tree:
                    info = member.memory_info()
                    peak += getattr(info, "peak_wset", info.rss)
                    pids.add(member.pid)
                self.rss = max(self.rss or 0, peak / 1048576)
            except psutil.Error:
                return
        if self.smi:
            try:
                output = subprocess.run(
                    [self.smi, "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                    text=True, capture_output=True, check=True, timeout=1,
                ).stdout
                wanted = {str(pid) for pid in pids}
                # Under the Windows WDDM driver model this column reads [N/A] and VRAM stays unmeasured.
                used = [int(mem) for a, sep, b in (line.partition(",") for line in output.splitlines())
                        if sep and a.strip() in wanted and (mem := b.strip()).isdigit()]
                if used:
                    self.vram = max(self.vram or 0, sum(used))
                    return
            except (OSError, subprocess.SubprocessError):
                self.smi = None
        # Linux amdgpu exposes the resident VRAM of each DRM client. Deduplicate repeated file descriptors.
        clients = {}
        try:
            for fd in (proc / "fdinfo").iterdir():
                try:
                    info = dict(line.split(":", 1) for line in fd.read_text().splitlines() if ":" in line)
                    value = info.get("drm-resident-vram", "").split()
                    if info.get("drm-driver", "").strip() == "amdgpu" and "drm-client-id" in info and len(value) == 2:
                        amount, unit = value
                        scale = {"B": 1, "KiB": 1024, "MiB": 1048576}.get(unit)
                        if scale:
                            key = info.get("drm-pdev"), info["drm-client-id"]
                            clients[key] = int(amount) * scale
                except (FileNotFoundError, PermissionError, ValueError):
                    continue
        except (FileNotFoundError, PermissionError):
            pass
        if clients:
            self.vram = max(self.vram or 0, sum(clients.values()) / 1048576)

    def lines(self, deadline):
        while time.monotonic() < deadline:
            self.sample_memory()
            line, sep, rest = self.buffer.partition(b"\n")
            if sep:
                self.buffer = bytearray(rest)
                line = line.decode(errors="replace").strip()
                if line.startswith("ERR "):
                    raise self.error(line[4:])
                if line:
                    yield line
                continue
            try:
                part = self.chunks.get(timeout=max(0, min(0.25, deadline - time.monotonic())))
            except queue.Empty:
                continue
            if not part:
                self.chunks.put(b"")  # stay closed for later reads
                raise self.error("backend closed its output")
            self.buffer.extend(part)
            if len(self.buffer) > 1048576:
                raise self.error("backend returned an oversized protocol line")
        raise self.error("backend timed out")

    def generate(self, ids, limit):
        if not ids or any(not 0 <= token < self.vocab for token in ids):
            raise ValueError(f"expected nonempty token IDs in 0..{self.vocab - 1}")
        if len(ids) + limit + 1 > self.context:
            raise ValueError(f"prompt and completion need {len(ids) + limit + 1} cells, context is {self.context}")
        request = f"GEN {limit} temperature=0 seed=1 {','.join(map(str, ids))}\n"
        self.process.stdin.write(request.encode())
        self.process.stdin.flush()
        start = time.monotonic()
        first = None
        tokens = []
        for line in self.lines(start + self.timeout):
            fields = line.split()
            if fields[0] == "T":
                if first is None:
                    first = time.monotonic() - start
                tokens.append(int(fields[1]))
            elif fields[0] == "DONE":
                count, prompt_tokens = map(int, fields[1:3])
                prompt_ms, decode_ms = map(float, fields[3:5])
                stop = fields[5]
                accepted, offered, reused = map(int, fields[6:9])
                if (count != len(tokens) or prompt_tokens != len(ids) or not tokens
                        or stop not in {"length", "stop"} or not 0 <= reused <= prompt_tokens
                        or not all(math.isfinite(ms) and ms >= 0 for ms in (prompt_ms, decode_ms))):
                    raise self.error(f"invalid or incomplete generation: {line}")
                return {"ids": tokens, "stop": stop, "first_token_s": first,
                        "prefill_tps": 1000 * (prompt_tokens - reused) / prompt_ms if prompt_ms else None,
                        "decode_tps": 1000 * count / decode_ms if decode_ms else None,
                        "drafts_accepted": accepted, "drafts_offered": offered}


def command(args, overrides=()):
    return [args.engine, "run", *args.options, *overrides]


def text_encoder(directory):
    from jinja2 import nodes
    from jinja2.ext import Extension
    from jinja2.sandbox import SandboxedEnvironment
    from tokenizers import Tokenizer

    class GenerationBlock(Extension):
        # The source template uses this marker to collect training masks.
        # Inference only needs the contents of the marked block.
        tags = {"generation"}

        def parse(self, parser):
            token = next(parser.stream)
            body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
            return nodes.CallBlock(self.call_method("render_body"), [], [], body).set_lineno(token.lineno)

        def render_body(self, caller):
            return caller()

    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    environment = SandboxedEnvironment(extensions=[GenerationBlock])
    template = environment.from_string((directory / "chat_template.jinja").read_text())

    def reject(message):
        raise ValueError(message)

    def encode(text, thinking=False):
        prompt = template.render(
            messages=[{"role": "user", "content": text}], tools=None,
            add_generation_prompt=True, enable_thinking=thinking,
            raise_exception=reject,
        )
        return tokenizer.encode(prompt, add_special_tokens=False).ids

    return tokenizer, encode


def chat(args):
    tokenizer = None
    if args.text is not None:
        tokenizer, encode = text_encoder(args.tokenizer_dir)
        ids = encode(args.text, thinking=args.thinking)
    else:
        ids = [int(value) for value in args.ids.replace(",", " ").split()]
    with Session(command(args), args.timeout) as session:
        result = session.generate(ids, args.tokens)
    print(tokenizer.decode(result["ids"], skip_special_tokens=True) if tokenizer is not None
          else json.dumps(result))


def trial(args, prompts, overrides, spec):
    runs = []
    with Session(command(args, (*overrides, "--spec", str(spec))), args.timeout, measure=True) as session:
        if session.mtp != bool(spec):
            raise RuntimeError("backend reported an unexpected MTP mode")
        for _ in range(args.runs):
            for ids in prompts:
                runs.append(session.generate(ids, args.tokens))
        resume = ["--spec", str(spec), *overrides]
        values = [run["decode_tps"] for run in runs if run["decode_tps"] is not None]
        prefill = [run["prefill_tps"] for run in runs if run["prefill_tps"] is not None]
        result = {"options": resume, "rss_mib": session.rss, "sampled_vram_mib": session.vram,
                  "startup_s": session.startup,
                  "decode_tps": statistics.median(values) if values else None,
                  "prefill_tps": statistics.median(prefill) if prefill else None,
                  "first_token_s": statistics.median(run["first_token_s"] for run in runs),
                  "drafts_accepted": sum(run["drafts_accepted"] for run in runs),
                  "drafts_offered": sum(run["drafts_offered"] for run in runs)}
    return result, [run["ids"] for run in runs]


def tune(args):
    prompts = [[int(word) for word in line.replace(",", " ").split()]
               for line in args.prompts.read_text().splitlines() if line.strip()]
    if not prompts:
        raise ValueError("the prompt corpus is empty")
    reference_metrics, reference = trial(args, prompts, (), 0)
    results = []
    for placement in args.placement or [None]:
        where = () if placement is None else ("--ram-mib", placement[0], "--vram-mib",
                                               placement[1], "--ring", placement[2])
        for chunk in args.chunk or [None]:
            overrides = where if chunk is None else (*where, "--chunk", str(chunk))
            for spec in args.spec or [1, 2, 3]:
                print(f"Testing spec={spec} {shlex.join(overrides)}".rstrip(), file=sys.stderr)
                try:
                    result, ids = trial(args, prompts, overrides, spec)
                    result["greedy_parity"] = ids == reference
                    result["within_limits"] = all(
                        limit is None or (value is not None and value <= limit)
                        for limit, value in [(args.rss_limit_mib, result["rss_mib"]),
                                             (args.vram_limit_mib, result["sampled_vram_mib"])]
                    )
                    results.append(result)
                except (RuntimeError, OSError, ValueError) as exc:
                    results.append({"options": ["--spec", str(spec), *overrides], "error": str(exc)})
    eligible = [r for r in results if r.get("greedy_parity") and r.get("within_limits")
                and r.get("decode_tps") and r.get("drafts_offered")]
    best = max(eligible, key=lambda r: r["decode_tps"], default=None)
    print(json.dumps({"reference": reference_metrics, "candidates": results, "fastest": best}, indent=2))
    return 0 if best else 1


def placement(value):
    parts = value.split(":")
    if len(parts) != 3 or not parts[0].isdigit() or not parts[2].isdigit() or (
            parts[1] != "auto" and not parts[1].isdigit()):
        raise argparse.ArgumentTypeError("expected RAM_MiB:VRAM_MiB|auto:RING_SLOTS")
    return parts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    chat_args = sub.add_parser("chat", help="one text prompt or token sequence")
    prompt = chat_args.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--text")
    prompt.add_argument("--ids")
    chat_args.add_argument("--tokenizer-dir", type=Path, default=Path("assets/tokenizer"))
    chat_args.add_argument("--thinking", action="store_true")
    tune_args = sub.add_parser("tune", help="measure and verify lossless MTP settings")
    tune_args.add_argument("--prompts", type=Path, required=True, help="one token-ID prompt per line")
    tune_args.add_argument("--placement", type=placement, action="append")
    tune_args.add_argument("--chunk", type=int, action="append")
    tune_args.add_argument("--spec", type=int, choices=(1, 2, 3), action="append")
    tune_args.add_argument("--runs", type=int, default=2)
    tune_args.add_argument("--rss-limit-mib", type=int)
    tune_args.add_argument("--vram-limit-mib", type=int)
    for subparser in (chat_args, tune_args):
        subparser.add_argument("--engine", default=str(ENGINE))
        subparser.add_argument("--timeout", type=float, default=600, help="startup or request timeout in seconds")
        subparser.add_argument("--tokens", type=int, default=64)
        subparser.add_argument("options", nargs=argparse.REMAINDER, metavar="-- ENGINE_OPTIONS")
    args = parser.parse_args()
    if args.options[:1] == ["--"]:
        args.options.pop(0)
    if args.tokens < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--tokens and --timeout must be positive")
    if args.mode == "tune" and args.runs < 1:
        parser.error("--runs must be positive")
    try:
        if args.mode == "tune":
            return tune(args)
        chat(args)
        return 0
    except (RuntimeError, OSError, ValueError, ImportError) as exc:
        print(f"blyat: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
