# Qwen4-35B-A3B-UD-IQ4_XS

Deployment configuration, PCIe topology notes, and inference benchmarks for running **Unsloth Dynamic v3.1 `Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS`)** at **131,072 context** on a dual NVIDIA RTX 3060 (24 GB total VRAM) Linux workstation.

## Model & Quantization Overview

* **Upstream Repository:** [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
* **Architecture:** Hybrid Gated DeltaNet + sparse attention MoE (35B MoE backbone, ~3B active parameters per token)
* **Auxiliary Modules:**
  * **N-Gram Embedding ("Engram") Table:** Stored in shard 2 (`Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`, 11.52 GB) and streamed on demand from NVMe SSD via `mmap` (`-ot per_layer_token_embd=CPU`), keeping the entire table off GPU VRAM.
  * **Multi-Token Prediction (MTP) Head:** Embedded directly in shard 1 (`Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`, 20.0 GB), enabling native speculative decoding (`--spec-type draft-mtp --spec-draft-n-max 2`) with zero external draft model.
* **Native Context Window:** 1,048,576 tokens (configured at `131,072` tokens with `q4_0` KV cache).

| Shard / Component | File | On-Disk Size | Residency |
| :--- | :--- | :--- | :--- |
| **MoE Backbone + MTP Head** | `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | 20.0 GB | Split `50,50` across `CUDA0` & `CUDA1` |
| **N-Gram Engram Table** | `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` | 11.52 GB | Host `CPU_Mapped` / NVMe `mmap` |
| **KV Cache (131K, `q4_0`) + CUDA Graphs** | Runtime allocation | ~2.6 GB | Split across `CUDA0` & `CUDA1` |

---

## Workstation Hardware & Topology

| Component | Specification |
| :--- | :--- |
| **OS / Kernel** | Pop!_OS 24.04 LTS (`7.2.15-76070215-generic`, x86_64) |
| **CPU** | Intel Core i7-14700K (20 cores / 28 threads, up to 5.60 GHz, NUMA Node 0) |
| **Motherboard** | ASUSTeK COMPUTER INC. `Z790 MAX GAMING WIFI7` (Rev 1.xx) |
| **System Memory** | 32 GB DDR5 (31 GiB usable) |
| **Primary Compute (`CUDA0`)** | NVIDIA GeForce RTX 3060 12GB (`12288 MiB`, Ampere `sm_86`, PCI Bus `0000:01:00.0`, CPU-attached x16 slot) |
| **Secondary Compute (`CUDA1`)** | NVIDIA GeForce RTX 3060 12GB (`12288 MiB`, Ampere `sm_86`, PCI Bus `0000:05:00.0`, chipset-routed x4 slot) |
| **GPU Interconnect** | `PHB` (PCIe Host Bridge, shared NUMA Node 0 affinity `0-27`) |
| **Display Offload** | Intel UHD Graphics 770 iGPU enabled for desktop compositor (~366 MiB used on `CUDA0` vs. ~1,041 MiB without iGPU) |
| **NVIDIA Driver / CUDA** | Driver `595.104.02` / CUDA Toolkit `12.0` (`V12.0.140`) |
| **Inference Engine** | `llama.cpp` `1.1.1-dev` (`build 13019`, commit `7f6ead10d`, GCC `13.3.0`, `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86`) |

---

## Quick Start

1. **Download the `UD-IQ4_XS` GGUF shards:**
   ```bash
   hf download unsloth/Qwen4-35B-A3B-GGUF \
     --include "*UD-IQ4_XS*" \
     --local-dir /models/Qwen4-35B-A3B-GGUF
   ```
2. **Launch `llama-server`:**
   ```bash
   chmod +x launch-qwen4-35b-a3b.sh
   ./launch-qwen4-35b-a3b.sh
   ```

---

## Benchmark Telemetry (`131,072` Context, Thinking Mode Enabled)

Measured during multi-turn Markdown document analysis (`6,365` initial prompt tokens expanding to `14,440` context tokens) with `--spec-type draft-mtp --spec-draft-n-max 2` and CUDA graphs active:

| Workload Phase | Context Depth | Tokens | Speed | MTP Acceptance / Mean Step |
| :--- | :--- | :--- | :--- | :--- |
| **Cold Prompt Prefill (`task 0`)** | 0 → 6,365 | 6,365 | **1,611.6 t/s** *(1,733.6 t/s peak)* | — |
| **Initial Decode (`task 0`)** | 6,365 → 6,534 | 169 | **84.10 t/s** | 63.5% (`2.27` tok/step) |
| **Sustained Reasoning (`task 84`)** | 6,534 → 11,261 | 4,644 | **81.38 t/s** *(93.17 t/s 3s peak)* | 59.5% (`2.19` tok/step) |
| **Deep Multi-Turn (`task 2207`)** | 11,261 → 14,440 | 2,451 | **75.89 t/s** | 53.2% (`2.06` tok/step) |
| **LCP Cache Hit Prefill (`task 84`)** | 6,534 (`f_sim = 0.987`) | 85 | **412.4 t/s** (`206 ms`) | — |

* **CUDA Graph Stability:** `3,333` graphs reused across turns with `0 / 0` graph reallocations.

---

## Key Tuning Insights

1. **Pin the 11.52 GB Engram Table to CPU/`mmap` (`-ot per_layer_token_embd=CPU`):**
   Without `-ot per_layer_token_embd=CPU` (paired with `--load-mode mmap --lazy-mode on`), `llama-server` attempts to offload all 31.5 GB of weights onto the 24 GB dual-3060 pool and hits an immediate VRAM OOM. Ensure no literal double quotes surround the `-ot` regex when invoking via wrapper scripts.
2. **Prevent `cudaGraphInstantiate` OOM on Decode:**
   At 131K context with MTP active, `q8_0` KV cache leaves insufficient headroom on `CUDA1` (`0000:05:00.0`) when `llama.cpp` instantiates CUDA decode graphs on the first generated token. Pairing `--tensor-split 50,50` with `--cache-type-k q4_0 --cache-type-v q4_0` frees ~800 MB across the two GPUs, allowing CUDA graphs to instantiate cleanly with zero reallocations.
3. **Built-In MTP Sweet Spot (`--spec-draft-n-max 2`):**
   A draft depth of `2` achieves ~53–64% acceptance (`2.06–2.27` tokens per step) on this 3B-active MoE, sustaining >80 t/s generation across consumer PCIe x16/x4 slots with `PHB` interconnect.
4. **Thinking Mode Sampling & Budget:**
   Uses Qwen4's Thinking Mode sampling defaults (`--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 --repeat-penalty 1.0`) with `--reasoning-format deepseek` and `--reasoning-budget -1` so multi-step reasoning traces are never truncated mid-thought.
