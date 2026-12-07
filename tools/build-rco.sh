#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
base=4066b9d406ec1dd4f82809cd735f515adca607ce
loop=26f3644d9582028d79611b1412b1dfb61f7a69da
source_dir="$root/.llama-source"
loop_dir="$root/.loop-source"
backend=${1:-cpu}
if [[ $backend == cpu && $# -le 1 ]]; then
  options=(-DGGML_CUDA=OFF)
elif [[ $backend == cuda && $# -eq 2 && $2 =~ ^[0-9]+$ ]]; then
  options=(-DGGML_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=$2")
else
  echo "Usage: tools/build-rco.sh cpu | cuda 80" >&2
  exit 2
fi

checkout() {
  local path=$1 url=$2 sha=$3
  if [[ ! -e $path ]]; then
    git init -q "$path"
  fi
  if ! git -C "$path" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$path" fetch --depth 1 "$url" "$sha"
    git -C "$path" checkout --detach FETCH_HEAD
  fi
  if [[ $(git -C "$path" rev-parse HEAD) != "$sha" ]]; then
    echo "Expected $sha in $path" >&2
    return 1
  fi
}
apply() {
  if git -C "$source_dir" apply --check "$1" 2>/dev/null; then
    git -C "$source_dir" apply "$1"
  else
    git -C "$source_dir" apply --reverse --check "$1"
  fi
}

checkout "$source_dir" https://github.com/ggml-org/llama.cpp.git "$base"
checkout "$loop_dir" https://github.com/internet-projects/looped-qwen4.git "$loop"
apply "$loop_dir/llama.cpp/qwen4exp-loop.patch"
apply "$root/backend/llama-resident.patch"

build_dir="$root/build/rco-$backend"
cmake -S "$source_dir" -B "$build_dir" -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF "${options[@]}"
cmake --build "$build_dir" --target llama-server --parallel "${JOBS:-2}"
