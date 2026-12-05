---
title: "Squeezing a looped transformer onto a Tesla T4: SenseNovaKV, with honest numbers"
thumbnail: /blog/assets/sensenovakv/thumbnail.png
authors:
- user: Sachin0496as
---

# Squeezing a looped transformer onto a Tesla T4: SenseNovaKV, with honest numbers

**Loops multiply compute, but they multiply the KV cache too. I built kernels, a compressed latent cache, and a distillation recipe for SenseNova-Loop-9B — a 9B looped transformer — and measured how far the cache can shrink before the model notices. The answer so far: 15.7× smaller with +1.9% perplexity, and up to 80× smaller if you accept +18%.**

Last month I wrote about running 27B-class models on an 8 GB laptop, and about the looped-inference detour that mostly failed: sharing a cache across a model's repeated passes kept breaking my quality gates. This project is the follow-up, aimed at one specific model instead of a whole bench: **SenseNova-Loop-9B** (Apache-2.0, published on Hugging Face by SenseNova). I am not affiliated with SenseNova; this is an independent engineering study of their published weights.

The goal was narrow and unglamorous: make a 9B looped transformer decode usefully fast on a **Tesla T4** — an aging Turing card with 16 GB and no modern dequant-and-matmul path — by attacking the two things that decide small-GPU inference: kernel latency and KV-cache bytes. The code name for the work is SenseNovaKV.

Everything below was measured on Kaggle T4 sessions, against PyTorch references, and I will mark what is measured, what is an estimate, and what has not been shown yet. The full methodology lives in my project report; this article is the honest summary.

## Why looped transformers are a KV-cache problem

Facts first, from reading the released modeling code:

- SenseNova-Loop-9B has a Qwen3.5-style backbone: **Gated DeltaNet linear attention mixed with gated full attention, 3:1**, 32 physical layers.
- **Layers 4–27 run twice per token.** 32 layers become 56 executions.
- The full-attention layers are 3, 7, 11, 15, 19, 23, 27, 31 — and with looping, they contribute **14 KV visits per token**. Each visit caches its own keys and values.
- In fp16 that is **57,344 bytes per token of KV cache**, plus duplicated DeltaNet recurrent states (~87–91 MB per sequence, constant).
- The router runs a 20-step Sinkhorn on 2×2 matrices twice per layer — 96 of these "mHC" steps per decoded token.

A conventional 9B model would cache roughly 8 visits' worth of keys and values here. A looped one caches 14, because **every loop pass wants its own view of the history**. At 32K context that is about 1.8 GB of KV before the weights even load — on a 16 GB card shared with 4-bit weights, it is the difference between a working engine and an OOM.

So the plan had three parts: (1) low-latency kernels for the T4, (2) a compressed latent KV that trades bytes for a little quality, and (3) a distillation recipe to buy the quality back.

## Four CUDA kernels, each verified before benchmarked

Every kernel was checked against a PyTorch reference before any speed claim; the correctness numbers are per-kernel.

**Fused mHC step** (the router's Sinkhorn iteration). At T=1 it runs in 18.1 µs, correct to 0 ulp against the reference up to T=16. Per decoded token (96 steps) that is **1.7 ms, against 25 ms for torch.compile + CUDA graph and 550 ms for eager PyTorch**. It is still latency-bound at T=1 (7% of bandwidth) — the next version folds its second launch into the following GEMV.

**4-bit GEMV** (own format, group 64), for the 4-bit linear layers. 1,152 correctness checks pass, worst relative error 4.6e-4, weights rotated past L2 so the benchmark is not flattered by cache hits. Against cuBLAS fp16 at T=1: **3.29× on 4096×4096 at 98% of copy bandwidth, and 6.89× on the 248,320×4096 lm_head at 82%**. The honest weak spot: at T=8 (speculative-decoding verification batches) it only ties cuBLAS — a tensor-core path is needed there.

**Fused Gated DeltaNet decode step**, correct over 64 carried steps (state error 1.5e-7 relative, ≥99.99% of outputs within one bf16 ulp). Per token across 42 visits: **0.61 ms, against 13.9 ms for the CUDA-graph reference and 45.5 ms eager**. Caveat kept on the label: at T=1 the state sits in the T4's 4 MiB L2; with DRAM-resident states I estimate ~0.8 ms/token.

**FP4 latent attention** — the one that makes the compressed cache cheap to *read*, not just to store. A latent 256 cache is 416 B/token/layer against 4,096 for the original fp16 GQA cache (7–10× smaller per layer depending on latent size). The tensor-core v2 variant is correct to ≤5.8e-4 relative on the dequantized cache, and at 131,072 tokens of context it runs in **737 µs against 13,773 µs for SDPA fp16 GQA — 18.7×**. At 524K context: 2,651 µs against 55,010 µs, 20.7×. It reaches only 14–34% of bandwidth because of the FP4→fp16 dequant into shared memory — profiling that path is queued, not done.

## The KV design: how far can you shrink without training?

The cache design is DeepSeek-style: each full-attention layer stores a low-rank latent instead of full K/V, quantized to FP4 (E2M1 with E4M3 scales per 16 elements, a Hadamard rotation in some variants). Three sharing tricks stack on top: `pv` stores a latent per visit, `share` rebuilds loop visit 2 from visit 1's latent through a least-squares map, and `pair` lets layer pairs share one latent.

Measured on 64 WikiText-2 + 64 fineweb-edu sequences of 2,048 tokens each, Preview weights (the fineweb column is the more reliable one):

| Variant | KV bytes/token | Smaller by | fineweb PPL delta |
|---|---|---|---|
| base | 57,344 | 1× | 0 |
| pv512_fp4h | 4,032 | 14× | +2.2% |
| share512_fp4h | 2,304 | 25× | +5.4% |
| pv256_fp4 | 2,016 | 28× | +7.8% |
| share256_fp4h | 1,152 | 50× | +13.0% |
| share256_pair_fp4h | 720 | 80× | +18.2% |

Three findings fell out of the sweep. First, **FP4 on the latent is essentially free** (+0.05% — the latent space tolerates it better than raw K/V ever did in my earlier int2/int3 experiments). Second, **this cache is not very low-rank**: rank 256 keeps only 70–89% of the variance, rank 512 keeps 84–97%. Third — and this is the finding that connects back to my failed pass-sharing experiments — **loop visit 2's KV is only partly predictable from visit 1's latent** (linear R² 0.58–0.78). The DeepSeek-class byte counts are reachable without training, but the perplexity cost at 50–80× says the sharing must be *trained*, not assumed.

## Layer-local distillation: buying the gap back

The distillation setup trains only the latent K/V path of each full-attention layer (activation-aware SVD init, per-visit up-projections, FP4 latent + FP8 RoPE key with QAT) to match the teacher's attention output. Everything else — teacher queries and gates and norms, all FFN and DeltaNet weights — stays frozen, because that is where the knowledge lives.

Two configurations, measured on release weights against the teacher (WikiText-2 PPL 19.80, fineweb 14.87, MMLU 300-question probe 72.3%):

| | KV bytes/token | WikiText-2 PPL | fineweb PPL | MMLU |
|---|---|---|---|---|
| teacher | 57,344 | 19.80 | 14.87 | 72.3% |
| config A (loop-shared latent) | 4,416 (13×) | 20.49 (+3.5%) | 15.64 (+5.2%) | 68.7% |
| config E (shared + residual for pass 2) | 3,660 (15.7×) | 20.19 (+1.9%) | 15.40 (+3.6%) | 68.7% |

Config E's idea came straight from the error analysis: in config A, per-layer relative output error on first-pass visits was 0.09–0.32 after 4.1M training tokens, but **second-pass visits that reuse the first pass's latent sat at 0.41–0.56 and barely improved with training**. Cross-loop sharing is the main source of loss — each pass genuinely wants its own view. Giving the second pass a small 128-dim residual latent (config E) cut that error to 0.39–0.45 and beat config A on both size and perplexity.

The honest part: **MMLU is −3.7 points in both configs (±2.6 sampling error), so knowledge is not yet preserved at baseline.** Layer-local training has a ceiling; closing it needs end-to-end knowledge distillation, which is the next experiment, not a result I have.

## The engine so far

An end-to-end decode engine v1 ran on one T4 with release weights, all linear layers 4-bit in our format, the fused mHC and DeltaNet kernels, FP4 latent attention, under CUDA graphs. At 1K context: **15.5 tok/s (64 ms/token) against HuggingFace fp16 generate at 1.8 tok/s — 8.6×**, with 87% top-1 agreement and mean KL 0.048 against the fp16 model over 192 greedy steps (that includes the 4-bit weight rounding). A rough floor from pure weight reads is ~33 ms/token (estimate), so the engine is around 50% of its own roofline.

One claim I refuse to make yet: the engine's memory. 4-bit weights are 5.05 GB, KV at 1K is 63 MB, DeltaNet state 91 MB — but the *measured* process peak was 14.2 GiB because the HF reference model was still loaded in the same process, and the 8K benchmarks OOMed. The "under 8 GB" number is **not yet measured**; a v2 with a fresh process and packed weights is queued.

## What the loop-convergence literature doesn't give you

A recent paper (arXiv 2611.08977) proposes a per-token convergence signal for looped models, suggesting the second pass could sometimes be skipped for free. I tested it on this model: skipping the second loop pass for every token takes WikiText-2 perplexity from 18.8 to 88.9 (+372%), and the convergence measure r = ‖h₂ − h₁‖/‖h₁‖ (median 2.1 — the state is not converging) barely predicts the cost of skipping at all (Spearman 0.11 against KL). The 25% most-converged tokens cost as much to skip as the rest (ΔNLL 1.75 vs 1.49).

So: no free early exit, training-free. An exit would have to be trained in — which is consistent with the distillation story above. The second pass does real work, and its KV carries information the first pass's does not.

## What I'd tell someone starting this

- **A looped model punishes naive cache sharing.** Every visit wants its own view of the history. The least-squares bridge from pass 1 to pass 2 is the weakest link in every variant, and training it layer-locally improves it only part-way. Budget a residual for pass 2 from the start — that is config E.
- **A KL gate can pass while generation fails.** A looped-latent paper reports KL 0.016 at 4× compression while GSM8K falls from 0.82 to 0.59; my per-token gates had the same blind spot in a milder form. Gate on generation quality (perplexity, a benchmark probe), not just drift.
- **Label your own numbers.** Expert-trace studies from document forwards are not decode traces; a passkey harness that scores 0/9 including the fp16 baseline is an invalid test, not a data point. Everything I could not measure is marked as such in the report.

## Status

- Kernels: done, correct against references, benchmarked.
- Training-free KV analysis: done (tables above).
- Layer-local distillation: configs A and E measured; knowledge preservation **not yet shown** — end-to-end KD is next.
- Engine v2 (fresh-process memory measurement, 8K/32K contexts): queued.
- Then: tensor-core GEMV for verification batches, MTP self-speculative decoding (the model ships an MTP head), and profiling the attention dequant path.

The code is not public yet; when it is, it will land on my GitHub. The predecessor experiments — two 27B-class models on an 8 GB laptop, the failed pass-sharing gates, and the SSD-cache fact check — are on my portfolio, sachin0496.github.io.

Numbers are everything here, so I will keep the report's own closing rule: the kernels are real and fast; the ~1 KB/token cache is real but costs quality until distillation proves otherwise. Everything else on this page is an estimate or pending, and labeled as such.
