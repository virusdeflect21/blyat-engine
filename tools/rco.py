#!/usr/bin/env python3
"""Run the pinned DASLab Qwen4 model with resident host weights."""

import argparse
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
HF = "https://huggingface.co"
RCO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/d843d9a5b838618a768f58e9333c361ec41b53d5"
LOOP_REPO = "netprojects/Looped-Qwen4/resolve/483c30d9528fcb218ba2027ce3a63021be6beae8"
GIB = 1024**3


@dataclass(frozen=True)
class Artifact:
    repo: str
    path: str
    size: int
    sha256: str


MODELS = {
    "iq3-xxs": Artifact(RCO, "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", 15537914144,
                        "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033"),
    "iq2-s": Artifact(RCO, "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", 13386391840,
                      "d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11"),
}
ENGRAM = Artifact(RCO, "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", 21760487616,
                  "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e")
LOOP = Artifact(LOOP_REPO, "Qwen4-35B-A3B/looped-qwen4-loop.gguf", 93654944,
                "a9388bb7be806a0546b0605c7af93645a4a04b32b22c8593b1c96d9e37136dd0")


def artifacts(args):
    base = (MODELS[args.quant], ENGRAM)
    return (*base, LOOP) if args.mode == "loop" else base


def validate(path, artifact, checksum=False):
    if not path.is_file() or path.stat().st_size != artifact.size:
        raise ValueError(f"{path} must contain exactly {artifact.size:,} bytes. Run rco.py fetch.")
    if checksum:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != artifact.sha256:
            raise ValueError(f"SHA-256 mismatch for {path}")


def fetch(args):
    args.assets.mkdir(parents=True, exist_ok=True)
    pending = []
    for artifact in artifacts(args):
        path = args.assets / artifact.path
        if path.exists():
            validate(path, artifact, checksum=True)
            continue
        partial = path.with_suffix(path.suffix + ".part")
        size = partial.stat().st_size if partial.is_file() else 0
        if size > artifact.size:
            raise ValueError(f"oversized partial download: {partial}")
        pending.append((artifact, path, partial, size))

    needed = sum(artifact.size - size for artifact, _, _, size in pending)
    available = shutil.disk_usage(args.assets).free
    if needed > available:
        raise ValueError(f"downloads need {needed / 1e9:.2f} GB more disk. Only {available / 1e9:.2f} GB is free")
    for artifact, path, partial, size in pending:
        path.parent.mkdir(parents=True, exist_ok=True)
        if size < artifact.size:
            subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--continue-at", "-",
                            "--output", str(partial), f"{HF}/{artifact.repo}/{artifact.path}"],
                           check=True)
        validate(partial, artifact, checksum=True)
        partial.replace(path)
        print(f"Verified {path}")


def available_ram():
    if not Path("/proc/meminfo").is_file():
        raise ValueError("the resident RCO path needs Linux; use the Strata laptop profile on Windows")
    meminfo = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    free = int(meminfo["MemAvailable"].split()[0]) * 1024
    cgroup = Path("/sys/fs/cgroup")
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if line.startswith("0::"):
            member = cgroup / line[3:].lstrip("/")
            if (member / "memory.max").exists():
                cgroup = member
            break
    for parent in (cgroup, *cgroup.parents):
        maximum, current = parent / "memory.max", parent / "memory.current"
        if maximum.is_file() and current.is_file():
            limit = maximum.read_text().strip()
            if limit != "max":
                stats = parent / "memory.stat"
                inactive = 0
                if stats.is_file():
                    usage = dict(line.split() for line in stats.read_text().splitlines())
                    inactive = int(usage.get("inactive_file", "0"))
                # A download can fill the cgroup with reclaimable file cache.
                free = min(free, int(limit) - int(current.read_text()) + inactive)
    return max(free, 0)


def preflight(args, required):
    # GPU offloading may reduce host use. The full file sum is conservative and
    # keeps large GPU and CPU runs from overcommitting the host filesystem cache.
    available = available_ram()
    if available < required + 3 * GIB:
        raise ValueError(f"resident startup needs about {(required + 3 * GIB) / GIB:.1f} GiB of available RAM "
                         f"including workspace. This run has {available / GIB:.1f} GiB")
    if args.gpu_layers == 0:
        import resource  # POSIX only; the RCO path is Linux-only, but plan and fetch work anywhere

        soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        if soft == resource.RLIM_INFINITY or soft >= required:
            return
        caps = next((line.split()[1] for line in Path("/proc/self/status").read_text().splitlines()
                     if line.startswith("CapEff:")), "0")
        if int(caps, 16) & (1 << 14):  # CAP_IPC_LOCK
            return
        if hard == resource.RLIM_INFINITY or hard >= required:
            resource.setrlimit(resource.RLIMIT_MEMLOCK, (hard, hard))
        else:
            raise ValueError(f"the CPU model requires roughly {required / GIB:.1f} GiB of locked memory. "
                             "Increase the process hard RLIMIT_MEMLOCK limit.")


def command(args):
    binary = args.backend or ROOT / "build" / (
        "rco-cuda" if args.gpu_layers != 0 else "rco-cpu") / "bin" / "llama-server"
    argv = [str(binary), "--model", str(args.assets / MODELS[args.quant].path),
            "--ple", str(args.assets / ENGRAM.path),
            "--blyat-resident", "--offline", "--jinja", "--no-ui",
            "--host", "127.0.0.1", "--port", str(args.port),
            "--ctx-size", str(args.context), "--parallel", "1", "--fit", "off",
            "--gpu-layers", str(args.gpu_layers),
            "--cache-type-k", "f16", "--cache-type-v", "f16", "--reasoning-effort", "xhigh"]
    if args.mode == "loop":
        argv.extend(["--loop-file", str(args.assets / LOOP.path), "--loop", str(args.passes),
                     "--spec-type", "none"])
    else:
        argv.extend(["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"])
    return argv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "fetch", "verify", "serve"))
    parser.add_argument("--assets", type=Path, default=Path("rco-assets"))
    parser.add_argument("--mode", choices=("loop", "mtp"), default="loop")
    parser.add_argument("--quant", choices=MODELS, default="iq3-xxs")
    parser.add_argument("--passes", type=int, choices=(2, 3), default=3)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--gpu-layers", type=int, default=0)
    parser.add_argument("--backend", type=Path)
    parser.add_argument("--port", type=int, default=3000)
    args = parser.parse_args()
    if not 64 <= args.context <= 262144 or not 0 <= args.gpu_layers <= 99 or not 1 <= args.port <= 65535:
        parser.error("expected context 64..262144, GPU layers 0..99, and port 1..65535")

    selected = artifacts(args)
    storage = sum(artifact.size for artifact in selected)
    try:
        if args.action == "plan":
            print(f"Model files: {storage / 1e9:.2f} GB. Estimated host budget: {(storage + 3 * GIB) / GIB:.1f} GiB.")
            print(shlex.join(command(args)))
        elif args.action == "fetch":
            fetch(args)
        elif args.action == "verify":
            for artifact in selected:
                path = args.assets / artifact.path
                validate(path, artifact, checksum=True)
                print(f"Verified {path}")
        else:
            preflight(args, storage)
            for artifact in selected:
                validate(args.assets / artifact.path, artifact)
            argv = command(args)
            os.execv(argv[0], argv)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"blyat-rco: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
