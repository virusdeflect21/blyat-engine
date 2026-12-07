# blyat-engine

Quality-first local Qwen4 inference with resident weights. The recommended model is DASLab's **Qwen4-35B-A3B GSQ-RCO IQ3_XXS** with its **Q8_0 Engram table** and **Jason Titus's recurrent-depth adapter v2.2**.

DASLab measured 76.08 on its five-benchmark task average for IQ3_XXS and 75.91 for the BF16 base model. IQ3_XXS is a mixed-precision quantization with an average of 3.25 bits per weight. Those results used the BF16 Engram table. DASLab did not report the same benchmark with Q8_0 Engram or the Titus adapter. [DASLab model card](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [Titus v2.2 results](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)

## Run GSQ-RCO

On Linux with Python 3.11+, a compiler, CMake, Git, and curl:

```sh
tools/build-rco.sh cpu
# tools/build-rco.sh cuda 80   # example for an A100, with the CUDA toolkit installed
python3 tools/rco.py plan
python3 tools/rco.py fetch
python3 tools/rco.py serve
# On a GPU build, add --gpu-layers 99 if the device can hold the weights.
```

The launcher uses FP16 KV, a single sequence, and the model's `xhigh` reasoning effort. It starts an OpenAI-compatible server on `127.0.0.1:3000`.

```sh
curl http://127.0.0.1:3000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain why bread rises."}],"max_tokens":256}'
```

- **Titus loop** is the default. `--passes 2` reduces recurrent compute. The adapter is loaded from a pinned, SHA-256-verified GGUF sidecar.
- **MTP** uses the same DASLab checkpoint with `--mode mtp` on the serve command. The pinned GGUF backend supports MTP and the Titus loop separately.
- **Q8_0 Engram** uses the publisher's smaller table and saves 19.20 GB compared with the BF16 file. Both available model tiers use Q8_0 Engram.
- **IQ2_S** is the smaller option. Add `--quant iq2-s` to both fetch and serve. DASLab measured 72.31 on its task average for this variant, or 95.3% of the BF16 baseline with the BF16 Engram table.

### Memory and storage

The Q8_0 Engram file is **21.76 GB** by itself. At a 4K context the IQ3_XXS configuration has **37.39 GB of files** and a conservative startup estimate of **37.8 GiB available RAM**. IQ2_S has **35.24 GB of files** and an estimate of **35.8 GiB available RAM**. Choose a machine with at least **48 GiB of total system RAM** for CPU-only use to leave room for the OS and other processes. Larger contexts increase runtime memory. GPU offloading can put part of the backbone in VRAM, while the Engram table stays in host RAM. The launcher uses a conservative host estimate even with GPU offloading enabled.

The patched backend reads the model files during startup, disables on-demand tensor reads, and locks host weights in RAM. Lock failure stops startup. On Linux the process needs a high enough hard `RLIMIT_MEMLOCK` or the `CAP_IPC_LOCK` capability. Once loaded, generation uses the resident model and does not stream experts or Engram rows from SSD. The server has no configured disk cache. The SSD can still be used by the OS or other processes. Downloads are checksum-verified and resumed from partial files.

The current 8 GiB Cloud PC cannot hold even the Q8_0 Engram table. It has no GPU, and its free storage is smaller than either backbone GGUF. The preflight checks available memory and disk space before starting a full-model load or download.

## Run Titus and MTP together on Strata

The C launcher's default `quality` profile provides the other compatibility path. It uses **Strata Ultra**, **Q8_0 Engram**, **FP16 KV**, and the fork's **Titus plus MTP** execution. It loads all target experts into pinned RAM or VRAM and refuses to start if the Engram table cannot be locked in RAM. It defaults to two MTP drafts and three loop passes.

```sh
make
tools/build-backend.sh cuda 61  # Pascal, CUDA 12.x
# tools/build-backend.sh hip gfx1030
tools/assets.sh fetch assets ultra
build/blyat-engine run --assets assets --backend build/strata-cuda/strata-q4-lite
```

The default quality profile places the output projection, token embeddings, and MTP experts in host RAM to conserve VRAM. The Ultra and Engram files together are about **49.84 GB** before the MTP and loop files. Plan for **64 GiB of system RAM** when targeting a small GPU. Full-model fit and speed on a 3 GB card still need measurement. For the raw-token protocol, wait for `READY`, send `GEN 32 temperature=0 seed=1 248045,872,198`, and read the `T` lines until `DONE`. Send `QUIT` to exit. For optional text input, install `jinja2` and `tokenizers` and use `tools/blyat.py chat`.

The older `3gb`, `tiny`, `balanced`, and `fast` C profiles are explicit compatibility options. They use the Compact model and Q4 Engram with SSD-backed expert placement. Fetch those assets with `tools/assets.sh fetch assets compact` if you need to reproduce the prior setup. The Strata fork is pinned to [`50b4006`](https://github.com/aiordanescu/Strata/tree/50b4006c2f4fa52f0f0af52477f6b39ab9dee65f). [Strata model card](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)

## Verification

```sh
make test
python3 tools/blyat.py tune --prompts bench/prompts.ids --tokens 64 --runs 2 -- \
  --assets assets --backend build/strata-cuda/strata-q4-lite
```

The Strata tuner compares MTP candidates to a greedy reference, rejects candidates that change the output tokens, and reports decode speed and sampled memory. Its VRAM and RSS limits apply to process measurements. Use a longer prompt near your intended context limit and inspect machine-wide memory and swap activity when verifying a fit.
