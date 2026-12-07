#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source_dir=${BLYAT_STRATA_SOURCE:-"$root/.strata-source"}
revision=50b4006c2f4fa52f0f0af52477f6b39ab9dee65f
backend=${1:-}
arch=${2:-}
if [[ -z $arch || ( $backend != cuda && $backend != hip ) ]]; then
  echo "Usage: tools/build-backend.sh cuda 86 | hip gfx1030" >&2
  exit 2
fi
build_dir="$root/build/strata-$backend"
if [[ ! -e "$source_dir" ]]; then
  git init "$source_dir"
  git -C "$source_dir" fetch --depth 1 https://github.com/aiordanescu/Strata.git "$revision"
  git -C "$source_dir" checkout --detach FETCH_HEAD
fi
if [[ $(git -C "$source_dir" rev-parse HEAD) != "$revision" ]]; then
  echo "Expected Strata checkout at $revision in $source_dir" >&2
  exit 1
fi
patch="$root/backend/strata.patch"
if git -C "$source_dir" apply --check "$patch" 2>/dev/null; then
  git -C "$source_dir" apply "$patch"
else
  git -C "$source_dir" apply --reverse --check "$patch"
fi
if [[ $backend == cuda ]]; then
  options=(-DQ4LITE_HIP=OFF "-DQ4LITE_CUDA_ARCH=$arch")
else
  options=(-DQ4LITE_HIP=ON "-DQ4LITE_HIP_ARCH=$arch")
fi
cmake -S "$source_dir/engine/src/q4lite" -B "$build_dir" -DCMAKE_BUILD_TYPE=Release -DQ4LITE_VENDORED_ZSTD=ON "${options[@]}"
cmake --build "$build_dir" --target strata-q4-lite --parallel "${JOBS:-2}"
