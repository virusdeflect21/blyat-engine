# blyat-engine

A Linux inference runtime designed for a **3 GB GPU and 8 GB of system RAM**. It targets the Qwen4-35B-A3B Compact pack, the Q4 Engram lookup table, Jason Titus's recurrent-depth adapter, and MTP speculative decoding.

Blyat provides a small C launcher, native memory and loading changes, and a benchmark that checks greedy token parity. Model computation uses a pinned and patched Strata Q4 Lite backend. The launcher replaces itself with the backend, so inference needs one process and the token protocol needs no Python.

**Hardware status.** The 3 GB / 8 GB profile is a fit target. Full-model generation, memory peaks, speed, and token parity need validation on a physical GPU. The published Strata model weights occupy about 23.5 GB across the required files. Use a local SSD whose filesystem supports direct I/O.

## Build and run

Use a GPU toolchain, GCC or Clang, GNU Make, Git, CMake 3.24+, curl, and at least 24 GB of free SSD space for the assets, plus build space. The C launcher only needs a C compiler and Make.

```sh
make
tools/build-backend.sh cuda 61             # Pascal GTX 1060, use CUDA 12.x
# tools/build-backend.sh cuda 75           # Turing
# tools/build-backend.sh hip gfx1030      # example AMD build, requires matching ROCm
tools/assets.sh fetch assets
```

Install the optional client dependencies if you want text input. The launcher and token-ID benchmark work without them.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install 'jinja2>=3.1,<4' 'tokenizers>=0.23,<1'
.venv/bin/python tools/blyat.py chat --text 'Explain why bread rises.' --tokens 96 -- \
  --assets assets --backend build/strata-cuda/strata-q4-lite
```

The backend also takes raw token IDs and can stay resident for multiple requests. Start it interactively, wait for `READY`, and enter a line such as `GEN 32 temperature=0 seed=1 248045,872,198`. The process emits one `T <id>` per output token and a final `DONE` line. Send `QUIT` after the reply.

```sh
build/blyat-engine run --assets assets --backend build/strata-cuda/strata-q4-lite
build/blyat-engine plan --assets assets --backend build/strata-cuda/strata-q4-lite
```

The fork is pinned to commit [`50b4006`](https://github.com/aiordanescu/Strata/tree/50b4006c2f4fa52f0f0af52477f6b39ab9dee65f). The asset helper pins both Hugging Face revisions and verifies SHA-256 checksums before renaming partial downloads. The Titus adapter uses the exact checkpoint revision documented by the fork. [Compact model card](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) · [Titus adapter](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/tree/7b08957d6bf36562a825e3c248285c37f6c361b6)

## Memory policy

| Profile | Context | Prefill chunk | Host target for routed experts | KV | MTP draft width |
| --- | ---: | ---: | ---: | --- | ---: |
| `3gb` (default) | 1,024 | 16 | 3,584 MiB | Q4 | 1 |
| `tiny` | 512 | 8 | SSD ring only in practice | Q4 | 1 |
| `balanced` | 4,096 | 64 | 768 MiB | INT8 | 2 |
| `fast` | 4,096 | 256 | 3,072 MiB | INT8 | 2 |

The first two profiles put target routed experts in pinned host RAM or on SSD and put MTP experts in pinned host RAM. GPUs without virtual memory support can use the zero expert VRAM cap. The remaining profiles use the fork's elastic GPU/host/SSD placement and require device virtual memory support. All profiles default to two recurrent passes. Switching to three adds a pass and its state. Q4 KV is a lossy memory trade-off.

- **VRAM.** The Compact manifest puts the target trunk at about 2,157 MiB with the token embedding table in RAM. The drafter's FP32 trunk adds about 203 MiB. KV, GDN state and rewind buffers, the loop adapter, scratch, and driver allocations add to those figures. Per-layer GDN rewind storage follows the MTP window width. The default keeps the output head on GPU. `--head-host on` moves another 496 MiB to mapped host RAM and makes output projection PCIe-bound.
- **RAM.** Routed expert placement uses a bounded SSD staging ring. With `--ring 0`, ring slots are bounded by the number of experts a prefill or verification batch can route to in one layer. The configured RAM target covers tier placement. The minimum ring, mapped embeddings and MTP experts, and the OS need their own headroom. Engram reads its quantized rows directly from SSD.
- **Speed.** The cache prioritizes experts in the repeated layers. The MTP drafter reads up to 65,536 vocabulary rows by default, while the verifier scores the full target vocabulary. The draft head can change draft acceptance. Greedy parity is checked on the measured prompts in the tuning command.

Every profile stays within **one model instance**. To reduce memory further, lower `--context` and `--chunk`, or switch to `--profile tiny`. If the GPU cannot allocate the model with `3gb`, try `--head-host on`. If host memory is tight, lower `--ram-mib` and use `--ring 0`; both choices increase SSD traffic.

## Measure fit and speed

Run on a clean target machine with the model on SSD. The included corpus covers prose, code, mathematics, and a small design task. The tuner keeps the model, pass count, and KV format fixed, builds a greedy reference with MTP disabled, then compares candidates that actually offer drafts. It selects the highest median decode rate among candidates with exact output parity and measured memory within the requested thresholds.

```sh
python3 tools/blyat.py tune --prompts bench/prompts.ids --tokens 64 --runs 2 \
  --chunk 8 --chunk 16 --chunk 32 --placement 3584:0:256 \
  --rss-limit-mib 7000 --vram-limit-mib 2861 -- \
  --assets assets --backend build/strata-cuda/strata-q4-lite > results.json
```

Here 2,861 MiB is just below 3 GB in decimal bytes. The RAM limit is for process RSS, with a separate allowance for the OS. Check total VRAM and system memory on the machine as well. VRAM is sampled per process through NVIDIA's tooling or Linux amdgpu DRM accounting. Sampling may miss short peaks and unavailable measurements disqualify a candidate when a limit is supplied. RSS excludes reclaimable page cache and may exclude driver allocations. Run a long prompt near the context limit and check for swapping before relying on a fit. On Pascal, compile with CUDA 12.x on a compatible build host. Newer CUDA toolkits dropped Pascal offline compilation.

`make test` verifies argument validation, the token protocol, and tuning decisions on a deterministic fixture. The bundled tests require no GPU or model download.
