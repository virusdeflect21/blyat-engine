#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 || $# -gt 3 || ( $1 != fetch && $1 != verify ) ]]; then
  echo "Usage: tools/assets.sh fetch|verify [assets-directory] [ultra|compact]" >&2
  exit 2
fi
action=$1
dir=${2:-assets}
tier=${3:-ultra}
if [[ $tier != ultra && $tier != compact ]]; then
  echo "Expected ultra or compact" >&2
  exit 2
fi
if [[ $action == fetch ]]; then
  mkdir -p -- "$dir"
fi
cd -- "$dir"
base=https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/e41f3637798568c4e0f7844bf14c217bbbe0f69e
titus=https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/resolve/7b08957d6bf36562a825e3c248285c37f6c361b6
while read -r tier_filter repo hash file; do
  if [[ $tier_filter != all && $tier_filter != "$tier" ]]; then continue; fi
  if [[ $action == fetch && ! -e $file ]]; then
    mkdir -p -- "$(dirname -- "$file")"
    url=$base
    if [[ $repo == titus ]]; then url=$titus; fi
    curl --fail --location --retry 3 --continue-at - --output "$file.part" "$url/$file"
    if ! printf '%s  %s\n' "$hash" "$file.part" | sha256sum --strict --check; then
      echo "Checksum failed for $file.part; remove the partial file before retrying." >&2
      exit 1
    fi
    mv -- "$file.part" "$file"
  else
    printf '%s  %s\n' "$hash" "$file" | sha256sum --strict --check
  fi
done <<'ASSETS'
compact strata 57bd0ebba1813cbbc0677803fe63ea35a09bb6131273da765a8a2dde979a4829 Qwen4-35B-A3B-Compact.strata
compact strata 2d98fe1c307fa80497dfc5e10ac47afddee0154a210f420431fe51831cda2c60 Qwen4-35B-A3B-PLE-Q4.gguf
ultra strata 63c6473c4e561457590e9b209ad6b0366011a60fdec12f6d74781e2bb2205438 Qwen4-35B-A3B-Ultra.strata
ultra strata d40e5a44c5859d1a9c215c219feb1108d212898f8f3b74565703e3147d7bbf56 Qwen4-35B-A3B-PLE-Q8_0.gguf
all strata a88c15d27b271bb379ff03755c49bea761d5c17ec55ddb0b3ef36e1a3eebcbc2 Qwen4-35B-A3B-MTP.strata
all titus cd1328a223cf9e8b30da5f44c8b051d909de5a1e7e6abf6f1cc3fb963c968494 ckpt_best_alesha_v3.safetensors
all titus c5c8f6f8e7a11d5189907bad32c18eab99f6aa59c918f5f86c9235837a5f1d1f ckpt_best_alesha_v3.json
all strata acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e tokenizer/tokenizer.json
all strata 33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0 tokenizer/chat_template.jinja
ASSETS
