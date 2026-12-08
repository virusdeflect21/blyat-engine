#!/usr/bin/env python3
"""Fetch or verify the pinned Strata model assets on Linux, macOS, or Windows."""

import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys


STRATA = "https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/e41f3637798568c4e0f7844bf14c217bbbe0f69e"
TITUS = "https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/resolve/7b08957d6bf36562a825e3c248285c37f6c361b6"


@dataclass(frozen=True)
class Asset:
    tier: str  # compact, ultra, or all
    base: str
    sha256: str
    path: str


ASSETS = (
    Asset("compact", STRATA, "57bd0ebba1813cbbc0677803fe63ea35a09bb6131273da765a8a2dde979a4829", "Qwen4-35B-A3B-Compact.strata"),
    Asset("compact", STRATA, "2d98fe1c307fa80497dfc5e10ac47afddee0154a210f420431fe51831cda2c60", "Qwen4-35B-A3B-PLE-Q4.gguf"),
    Asset("ultra", STRATA, "63c6473c4e561457590e9b209ad6b0366011a60fdec12f6d74781e2bb2205438", "Qwen4-35B-A3B-Ultra.strata"),
    Asset("ultra", STRATA, "d40e5a44c5859d1a9c215c219feb1108d212898f8f3b74565703e3147d7bbf56", "Qwen4-35B-A3B-PLE-Q8_0.gguf"),
    Asset("all", STRATA, "a88c15d27b271bb379ff03755c49bea761d5c17ec55ddb0b3ef36e1a3eebcbc2", "Qwen4-35B-A3B-MTP.strata"),
    Asset("all", TITUS, "cd1328a223cf9e8b30da5f44c8b051d909de5a1e7e6abf6f1cc3fb963c968494", "ckpt_best_alesha_v3.safetensors"),
    Asset("all", TITUS, "c5c8f6f8e7a11d5189907bad32c18eab99f6aa59c918f5f86c9235837a5f1d1f", "ckpt_best_alesha_v3.json"),
    Asset("all", STRATA, "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e", "tokenizer/tokenizer.json"),
    Asset("all", STRATA, "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0", "tokenizer/chat_template.jinja"),
)
TIERS = {"ultra": "ultra", "compact": "compact", "laptop": "compact"}


def selected(tier):
    return [asset for asset in ASSETS if asset.tier in ("all", TIERS[tier])]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, asset):
    if not path.is_file():
        raise ValueError(f"missing {path}. Run tools/assets.py fetch.")
    if digest(path) != asset.sha256:
        raise ValueError(f"SHA-256 mismatch for {path}")


def fetch(directory, tier):
    directory.mkdir(parents=True, exist_ok=True)
    for asset in selected(tier):
        path = directory / asset.path
        if path.exists():
            verify(path, asset)
            print(f"Verified {path}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        # curl ships with Windows 10 1803 and later. It resumes a partial file in place.
        curl = shutil.which("curl") or shutil.which("curl.exe")
        if not curl:
            raise ValueError("curl is required to download the assets")
        subprocess.run([curl, "--fail", "--location", "--retry", "3", "--continue-at", "-",
                        "--output", str(partial), f"{asset.base}/{asset.path}"], check=True)
        if digest(partial) != asset.sha256:
            raise ValueError(f"checksum failed for {partial}; remove the partial file before retrying")
        partial.replace(path)
        print(f"Verified {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "verify"))
    parser.add_argument("directory", nargs="?", type=Path, default=Path("assets"))
    parser.add_argument("tier", nargs="?", choices=tuple(TIERS), default="ultra",
                        help="ultra for the quality profile; compact (alias laptop) for the SSD-streaming profiles")
    args = parser.parse_args(argv)
    try:
        if args.action == "fetch":
            fetch(args.directory, args.tier)
        else:
            for asset in selected(args.tier):
                path = args.directory / asset.path
                verify(path, asset)
                print(f"Verified {path}")
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"blyat-assets: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
