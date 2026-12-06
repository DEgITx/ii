# The CUDA and TensorRT backends: speed and accuracy (stages 5.3-5.7)

`ii bench <model> --repeat 100` (CPU: 20-30 runs), median latency of one run, after warm-up runs. A run includes
copying the inputs to the GPU and the outputs back (pageable host memory) and runs the plan the planner chose with
all backends available (the plugin found through `II_PLUGIN_PATH`). Models in f32 from `tests/models/manifest.json`.

## NVIDIA GeForce RTX 5080 (Blackwell, sm_120, 16 GB), Intel Core Ultra 7 265KF, Windows 11

ii 0.1.0 (stage 5.3) built with MSVC 14.44, CUDA 13.2 (cuBLASLt 13.4, NVRTC 13.2), driver 610.88. GPU: f32 computes
in f32; "TF32" is `II_PLUGIN_OPTIONS=cuda.tf32=1`. CPU: ii-cpu, kernel variant `avx_vnni`, 20 threads.

| model | inputs | GPU, ms | GPU TF32, ms | CPU, ms | GPU vs CPU |
|---|---|---:|---:|---:|---:|
| ResNet-50 v1 | 2×3×224×224 | 3.30 | 2.32 | 21.7 | 6.6× |
| ResNet-50 v1 | 16×3×224×224 | 14.4 | 10.8 | 175 | 12× |
| YOLOv8n | 1×3×640×640 | 3.65 | 3.50 | 17.6 | 4.8× |
| BERT-base-uncased | 2×32 tokens | 3.97 | 3.65 | 18.0 | 4.5× |
| BERT-base-uncased | 8×128 tokens | 16.9 | 15.0 | 212 | 12.5× |
| MobileNetV2 | 2×3×224×224 | 1.45 | 1.29 | 3.38 | 2.3× |

Accuracy against ONNX Runtime 1.31 (CPU) on the same random inputs (`scripts/compare_onnxruntime.py`), GPU without
TF32: ResNet-50 max |error| 7.9e-6 (9e-7 of the largest value), YOLOv8n 6.7e-4 of values up to 640 (1e-6), BERT
3.8e-5 of logits up to 20 (2e-6); cosine similarity 1.0000000 for all three.

Where the time goes (`ii run --profile`, which waits for every GPU step):

- **ResNet-50, N = 2**: convolutions are 96% of the run (`fused_conv` 3.6 ms in 49 steps, `conv` 0.19 ms), copies
  0.12 ms. Convolutions go through im2col and an f32 GEMM on the CUDA cores (about 5 TFLOP/s of the 58 TFLOP/s
  FP32 peak at this size); TF32 tensor cores cut the GEMM part. Implicit-GEMM convolutions without the im2col copy,
  f16 / bf16 inference and CUDA Graphs are the next steps for CNNs.
- **YOLOv8n**: convolutions 72%, copying the 4.9 MB input and the output 12%, `concat` / `split` 12%.
- **BERT, 8×128**: the output logits (8 × 128 × 30522 floats, 125 MB) are copied to pageable host memory; that copy is
  a large part of the run. Matrix products use cuBLASLt.
- The planner keeps BERT's attention-mask arithmetic (a few hundred bytes, i64) on the CPU and copies its result to
  the GPU once; every other step of the three models runs on the GPU.

Stage 5.4 (CUDA graphs: a run with the same memory as the previous one replays a recording of its kernels;
calibrated planner figures), same machine and settings, GPU without TF32:

| model | inputs | 5.3, ms | 5.4, ms | 5.4 without graphs, ms |
|---|---|---:|---:|---:|
| ResNet-50 v1 | 2×3×224×224 | 3.30 | 2.97 | 3.28 |
| ResNet-50 v1 | 16×3×224×224 | 14.4 | 13.6 | 13.9 |
| YOLOv8n | 1×3×640×640 | 3.65 | 2.62 | 3.63 |
| BERT-base-uncased | 2×32 tokens | 3.97 | 2.55 | 4.42 |
| BERT-base-uncased | 8×128 tokens | 16.9 | 18.4 | 19.1 |
| MobileNetV2 | 2×3×224×224 | 1.45 | 1.02 | 1.43 |

(BERT 8×128 is bound by copying its 125 MB of logits to pageable host memory, whose speed varies between runs.)

## TensorRT (stage 5.5)

Both plugins found (`II_PLUGIN_PATH`), the planner's plan: each of these models becomes one TensorRT engine (the
part's estimate beats ii-cuda's kernels). `ii bench <model> --repeat 300 --warmup 30 --memory <kind>` with fixed
dimensions (`--dims`) against `trtexec --onnx=<model> --useCudaGraph --iterations=1000 --warmUp=500` with the same
shapes (BERT: the same token ids), TensorRT 10.16.1, run back to back on an otherwise idle GPU. f32: `--noTF32` for
trtexec, no options for ii (strongly typed network, TF32 off); TF32: trtexec's default and
`II_PLUGIN_OPTIONS=tensorrt.tf32=1;cuda.tf32=1`.

`--memory` says where ii's inputs and outputs are: `host` — ordinary memory from the application (the outputs land
in the session's page-locked arena all the same); `pinned` — inputs in page-locked memory
(`Context::pinned_allocator()`), as trtexec has them; `device` — inputs and outputs in GPU memory
(`Context::allocate_tensor`), no copies at all. ii's times are wall-clock medians of `Session::run()`. trtexec reports
its latency (copy in + engine + copy out) and compute time (the engine alone) from CUDA events on the GPU, which leave
out the host's part of every query (launching, waking up when the GPU is done); its wall-clock time per query is
1 / throughput. Times in ms:

| model | inputs | ii-cuda 5.4 | ii host | ii pinned | trtexec latency | trtexec wall | ii device | trtexec compute |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ResNet-50 v1 | 2×3×224×224 | 2.97 | 1.52 | 1.46 | 1.50 | 1.59 | 1.38 | 1.48 |
| ResNet-50 v1 | 16×3×224×224 | 13.6 | 5.36 | 5.19 | 5.05 | 5.17 | 4.92 | 4.87 |
| YOLOv8n | 1×3×640×640 | 2.62 | 1.39 | 1.29 | 1.13 | 1.21 | 1.12 | 0.97 |
| BERT-base-uncased | 2×32 tokens | 2.55 | 1.51 | 1.53 | 1.38 | 1.48 | 1.25 | 1.18 |
| BERT-base-uncased | 8×128 tokens | 18.4 | 10.37 | 10.45 | 10.54 | 10.72 | 7.67 | 7.12 |
| MobileNetV2 | 2×3×224×224 | 1.02 | 0.47 | 0.44 | 0.37 | 0.45 | 0.36 | 0.35 |

TF32:

| model | inputs | ii pinned | trtexec latency | trtexec wall | ii device | trtexec compute |
|---|---|---:|---:|---:|---:|---:|
| ResNet-50 v1 | 2×3×224×224 | 1.16 | 1.07 | 1.16 | 1.06 | 1.04 |
| ResNet-50 v1 | 16×3×224×224 | 4.07 | 4.00 | 4.15 | 3.83 | 3.82 |
| YOLOv8n | 1×3×640×640 | 1.06 | 0.93 | 1.01 | 0.83 | 0.77 |
| BERT-base-uncased | 2×32 tokens | 1.19 | 1.09 | 1.18 | 0.91 | 0.89 |
| BERT-base-uncased | 8×128 tokens | 8.63 | 8.77 | 9.00 | 5.81 | 5.51 |
| MobileNetV2 | 2×3×224×224 | 0.36 | 0.30 | 0.38 | 0.28 | 0.28 |

With inputs in page-locked memory ii takes as long per query as trtexec does by the wall clock (within the spread of
repeated runs, a few percent); against trtexec's GPU-side latency the difference is the host's share of a query,
about 0.05-0.08 ms. In GPU memory ResNet-50 and MobileNetV2 run as fast as trtexec's engine; BERT's engine is 3-8%
and YOLOv8n's 8-15% slower than the one TensorRT builds from the ONNX file — ii's network differs from what
TensorRT's ONNX parser makes of the model (layer fusions TensorRT recognizes in the parser's patterns), the next thing
to compare layer by layer.

The first version of the plugin copied from and to ordinary memory, which made ii 6-40% slower than trtexec's latency
(BERT 8×128: 14.75 ms, 8.5 ms of it copying 125 MB of logits through the driver's staging buffer — 3.3 ms from
page-locked memory). Sessions that copy between the host and a GPU therefore keep their host arena in page-locked
memory (outputs arrive at full speed), and applications get such memory for inputs from
`Context::pinned_allocator()`. A single TensorRT step is recorded into a CUDA graph like a run of ii-cuda kernels
(without it ResNet-50 ×2 took 2.06 ms and MobileNetV2 1.00 ms: the engine's kernels launched one by one).

Accuracy against ONNX Runtime 1.31 (CPU), `scripts/compare_onnxruntime.py`, f32 plans: ResNet-50 max |error| 6.8e-6
(8e-7 of the largest value), YOLOv8n 7.3e-4 of values up to 640 (1.1e-6), BERT 3.4e-5 of logits up to 11.8 (2.9e-6),
MobileNetV2 9.5e-6 (1.2e-6); cosine similarity 1.0000000 for all.

Engine builds: the first run of a new model (or of shapes outside the engine's profile) builds the engine —
ResNet-50 and YOLOv8n about 22 s, BERT 17 s, small parts 0.2-2 s; later runs load it from the cache
(`<ii cache>/tensorrt`) in a second or a few (BERT's 420 MB of weights are hashed for the key). Language models are
unaffected: their quantized products, rope, KV-cache writes and attention with `kv_len` stay with ii-cuda, and the
small pieces between them are not worth an engine (Qwen2.5-0.5B q4_k_m: the same plan and speed with and without the
TensorRT plugin).

TensorRT 10.16.1 computes a softmax followed by a sum over all elements of a small tensor wrong when it fuses them
(reproduced with trtexec on a two-node ONNX model, [4, 4]); the translator reduces several axes in two layers, which
avoids it.

## Language models (stage 5.4)

`ii bench model.gguf --llm -r 5 --kv-type f16` against `llama-bench -p 512 -n 128 -ngl 99 -r 5 -ctk f16 -ctv f16`
of llama.cpp b12728 (the release build `win-cuda-13.5-x64`), same GGUF files, same machine: tokens per second of a
512-token prompt (pp512) and of generating 128 tokens one by one (tg128); ii runs the plan the planner chose (the
whole model on the GPU, the token embedding gathered on the CPU), autotuning cache filled.

| model | weights | test | ii | llama.cpp | ii / llama.cpp |
|---|---|---|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | q4_k_m (mostly q5_0) | pp512 | 57 580 | 63 374 | 0.91 |
| | | tg128 | 569 | 874 | 0.65 |
| Qwen3-0.6B | q8_0 | pp512 | 39 184 | 50 886 | 0.77 |
| | | tg128 | 380 | 677 | 0.56 |
| TinyLlama-1.1B-Chat | q4_k_m | pp512 | 31 255 | 41 537 | 0.75 |
| | | tg128 | 508 | 759 | 0.67 |
| Llama-3.2-1B-Instruct | q4_k_m | pp512 | 32 019 | 44 639 | 0.72 |
| | | tg128 | 510 | 720 | 0.71 |
| gemma-3-1b-it | q4_k_m | pp512 | 22 277 | 41 016 | 0.54 |
| | | tg128 | 334 | 517 | 0.65 |
| Qwen2.5-0.5B-Instruct | f16 | pp512 | 36 106 | 78 478 | 0.46 |
| | | tg128 | 432 | 593 | 0.73 |

For comparison, the CPU (ii-cpu, 20 threads, stage 4): Qwen2.5-0.5B q4_k_m pp512 ≈ 2 570, tg128 ≈ 157;
Llama-3.2-1B q4_k_m ≈ 1 180 / 85.

Where ii stands and why:

- **Decoding** (tg) is a CUDA graph of ~17 kernels per layer replayed once per token (Qwen2.5-0.5B: 1.55 ms of GPU
  time per token, of which the weights' memory traffic is ~0.5 ms). The kernels are short (1.5–6 µs) and their
  number, not the bandwidth, sets the time: llama.cpp fuses more per layer (normalization into the products,
  gate and up projections into one product with the activation, rope with the cache write). Planned: fused linear
  products sharing an input, residual additions in the products' epilogue.
- **Prompts** (pp): block-quantized weights are decoded to f16 and multiplied with x in f16 on cuBLASLt with f32
  accumulation (~90 TFLOP/s on this GPU); llama.cpp multiplies the quantized blocks with 8-bit activations on int8
  tensor cores (MMQ), which needs neither the decoding pass nor f16 accumulation. 16-bit weights multiply two f16
  parts of x (f32 precision) where llama.cpp accumulates in f16. gemma-3 has heads of 256 features, which the
  tensor-core attention does not cover yet (the CUDA-core kernel runs instead).
- Attention: the tensor-core kernel for prompts is 6–9× faster than the CUDA-core one at 512 tokens (Qwen2.5-0.5B:
  62 µs instead of 388 per layer; heads of 128: 124 instead of 717); decoding attention with split keys takes
  ~7 µs per layer at short contexts.

Accuracy (`ii generate --save-logits`, 64-71 positions of a fixed English text):

| model | GPU vs CPU: KL | GPU vs ii-ref (f32): KL | CPU vs ii-ref: KL |
|---|---:|---:|---:|
| Qwen2.5-0.5B q4_k_m | 3.2e-3 | 3.4e-6 | 3.8e-3 |
| Qwen3-0.6B q8_0 | 7.0e-3 | 2.4e-6 | 1.1e-2 |
| Qwen2.5-0.5B f16 | 3.0e-11 | | |

The GPU multiplies quantized weights with f32 (decoding) or f16 (prompt) activations, so it stays close to the
exact f32 reference; ii-cpu, like llama.cpp, quantizes activations to 8 bits, which is what separates GPU and CPU
logits of quantized models. With Hugging Face models (bf16 weights) the GPU matches transformers like the CPU:
`scripts/llm_tests.py --suite nightly` with `II_PLUGIN_PATH` set passes — logits within 8.2e-6 (Qwen2.5-0.5B) and
3.5e-6 (TinyLlama) of transformers, greedy generation equal for 64 / 128 tokens, TinyLlama's wikitext-2 perplexity
9.1393 (transformers 9.1365; the CPU's is the same), TinyLlama q4_k_m +3.76% over the float model.

Offload: Llama-3.2-1B q4_k_m with a context of 2048 needs ~1.2 GB on the GPU. With `--device-memory cuda:0=500M` the
planner moves the front of the model (108 operations, the KV cache included) to the CPU: the same greedy text,
133 tokens/s (GPU alone 509, CPU alone 85); with 250 MB, 103 tokens/s.

## The planner against hand-made plans (stage 5.6)

The same model run with plans made by hand — by restricting the backends (`--backends`) and by the plugins' test
options that make a backend take everything it can — and with the plan the planner makes by itself. Same machine and
build, idle GPU, f32 (TF32 off), inputs in page-locked memory (`--memory pinned`, the default).

| plan | how |
|---|---|
| CPU | `--backends ii-cpu,ii-ref` |
| ii-cuda | `--backends ii-cuda,ii-cpu,ii-ref`, `II_PLUGIN_OPTIONS=cuda.prefer=1`: every operation ii-cuda has a kernel for runs on the GPU |
| TensorRT + CPU | `--backends ii-tensorrt,ii-cpu,ii-ref`, `tensorrt.prefer=1`: TensorRT takes every part it can compile, the rest runs on the CPU |
| TensorRT + ii-cuda | `tensorrt.prefer=1;cuda.prefer=1`: TensorRT takes every part it can compile, ii-cuda the rest of the GPU's work |
| planner, ii-cuda | `--backends ii-cuda,ii-cpu,ii-ref`, no options |
| planner | all backends, no options |

ONNX models, `ii bench <model> --repeat 200 --warmup 30` (CPU: 30 runs), median ms:

| model | inputs | CPU | ii-cuda | TensorRT + CPU | TensorRT + ii-cuda | planner, ii-cuda | planner | planner / best by hand |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ResNet-50 v1 | 2×3×224×224 | 21.9 | 2.92 | 1.46 | 1.46 | 2.92 | 1.46 | 1.00 |
| ResNet-50 v1 | 16×3×224×224 | 179 | 13.24 | 5.19 | 5.18 | 13.24 | 5.17 | 1.00 |
| MobileNetV2 | 2×3×224×224 | 3.91 | 0.96 | 0.44 | 0.44 | 0.96 | 0.44 | 1.00 |
| YOLOv8n | 1×3×640×640 | 18.5 | 2.38 | 1.29 | 1.29 | 2.38 | 1.29 | 1.00 |
| BERT-base-uncased | 2×32 tokens | 20.7 | 2.04 | 1.52 | 1.50 | 2.04 | 1.52 | 1.01 |
| BERT-base-uncased | 8×128 tokens | 216 | 12.87 | 10.38 | 10.39 | 12.85 | 10.37 | 1.00 |

Language models, `ii bench <model> --llm -r 3 --kv-type f16`, tokens per second:

| model | test | CPU | ii-cuda | TensorRT + ii-cuda | planner, ii-cuda | planner | planner / best by hand |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct q4_k_m | pp512 | 2 460 | 55 074 | 53 051 | 54 032 | 54 849 | 1.00 |
| | tg128 | 153 | 577 | 567 | 577 | 578 | 1.00 |
| Llama-3.2-1B-Instruct q4_k_m | pp512 | 1 151 | 31 160 | 26 342 | 31 210 | 31 589 | 1.01 |
| | tg128 | 85 | 513 | 499 | 514 | 518 | 1.01 |
| Qwen2.5-0.5B-Instruct f16 | pp512 | 1 296 | 34 755 | 34 102 | 35 032 | 34 587 | 1.00 |
| | tg128 | 72 | 437 | 431 | 437 | 436 | 1.00 |

(Llama's ii-cuda and "planner, ii-cuda" columns are the means of two further runs: the two plans are the same — the
whole model on the GPU — and the first run differed by 5% by chance.)

The planner's plan is as fast as the best plan made by hand for every model, within the spread of repeated runs
(1-2%): CNNs and BERT become one TensorRT engine, and language models stay with ii-cuda, where giving TensorRT the
pieces between ii-cuda's kernels costs 2-15%. Without the TensorRT plugin the planner gives the GPU the whole model,
which is what `cuda.prefer` forces. TensorRT without ii-cuda is as fast as with it: the GPU's memory and queue then
come from the TensorRT plugin, whose queue records CUDA graphs since this comparison (before, an engine's kernels
were launched one by one there: ResNet-50 ×2 1.67 ms, MobileNetV2 0.77, BERT 2×32 1.86; `tensorrt.graphs=0`
turns recording off).

A GPU with too little memory: Llama-3.2-1B q4_k_m (context 2048, KV cache f16, ~1.1 GB on the GPU) with
`--device-memory cuda:0=<limit>`; the planner moves the front of the model to the CPU until the rest fits into the
limit minus a 10% reserve (`ii inspect --plan` shows where each operation runs and the memory used on the GPU):

| GPU memory limit | operations on the CPU (of 448) | GPU memory used (estimate) | pp512, tokens/s | tg128, tokens/s |
|---|---:|---:|---:|---:|
| none | 0 | 1.07 GiB | 31 492 | 515 |
| 1200 MB | 6 | 891 MiB | 29 412 | 480 |
| 1000 MB | 6 | 891 MiB | 30 491 | 465 |
| 800 MB | 121 | 720 MiB | 4 206 | 247 |
| 600 MB | 245 | 537 MiB | 2 287 | 176 |
| 500 MB | 299 | 447 MiB | 1 819 | 152 |
| 400 MB | 357 | 354 MiB | 1 551 | 129 |
| 300 MB | 413 | 269 MiB | 1 318 | 110 |
| 250 MB | 441 | 219 MiB | 1 251 | 109 |
| CPU alone | | | 1 151 | 85 |

ii has no manual per-layer placement (llama.cpp's `-ngl`); the hand-made alternatives to a split are layer
prefixes, which is what the planner cuts, and the table shows that each one that keeps more of the model on the CPU
is slower — so the plan that fills the limit (447 of 450 MiB at 500 MB) is the best of them. The 1000-1200 MB plans
gather the token embedding on the CPU instead of keeping a second copy of the tied embedding table (205 MB) on the
GPU. Below 400 MB the GPU keeps little more than the output head (the 205 MB q6_k matrix of the tied embedding),
and a few products whose weights fill what is left of the limit run on the GPU between CPU steps. Decoding (tg)
gains steadily with every megabyte; prompts lose most of the GPU's advantage
as soon as any layer runs on the CPU, which computes 512 tokens 27× slower — copying the CPU layers' weights to the
GPU for large prompts (as llama.cpp does) is left for later.

## Language models: fewer kernels and int8 tensor cores (stage 5.7)

`ii bench model.gguf --llm -r 8 --kv-type f16` with ii-cuda as in stage 5.4 (same machine, driver and llama.cpp
release; llama.cpp's figures are those of the stage 5.4 table), tokens per second:

| model | test | ii 5.4 | ii 5.7 | llama.cpp | ii / llama.cpp |
|---|---|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct q4_k_m | pp512 | 57 580 | 63 837 | 63 374 | 1.01 |
| | tg128 | 569 | 874 | 874 | 1.00 |
| Qwen3-0.6B q8_0 | pp512 | 39 184 | 45 878 | 50 886 | 0.90 |
| | tg128 | 380 | 638 | 677 | 0.94 |
| TinyLlama-1.1B-Chat q4_k_m | pp512 | 31 255 | 31 635 | 41 537 | 0.76 |
| | tg128 | 508 | 667 | 759 | 0.88 |
| Llama-3.2-1B-Instruct q4_k_m | pp512 | 32 019 | 34 657 | 44 639 | 0.78 |
| | tg128 | 510 | 634 | 720 | 0.88 |
| gemma-3-1b-it q4_k_m | pp512 | 22 277 | 35 488 | 41 016 | 0.87 |
| | tg128 | 334 | 476 | 517 | 0.92 |
| Qwen2.5-0.5B-Instruct f16 | pp512 | 36 106 | 37 167 | 78 478 | 0.47 |
| | tg128 | 432 | 591 | 593 | 1.00 |

Generating a token (GPU time per token from CUPTI activity records, 128 tokens from an empty cache of 1024):

| model | 5.4: GPU busy, kernels | 5.7: GPU busy, kernels | wall time per token |
|---|---:|---:|---:|
| Qwen2.5-0.5B q4_k_m | 1442 µs, 496 | 1022 µs, 244 | 1763 → 1257 µs |
| Llama-3.2-1B q4_k_m | 1747 µs, 336 | 1463 µs, 168 | 2002 → 1672 µs |

What changed (`docs/architecture.md` §12, part 5.7):

- **A layer in fewer kernels.** After planning, the projections of a layer become `fused_linear` nodes: q / k / v
  with the rms norm before them in one matrix-vector kernel per weight type (the norm scales the dot products at the
  end, its sums of squares accumulated while x is read), the output and down projections with the residual
  addition, gate and up with `silu(gate) * up` in one kernel. The KV-cache writes take the rope and the cast to f16
  with them (`fused_cache_update`). A decoding step of Qwen2.5-0.5B launches 244 kernels instead of 496; the gaps
  between kernels of the recorded step shrink with them.
- **Decoding attention** was 9-15 µs per layer whatever the number of keys (chains of dependent memory accesses and
  64-bit divisions in a block of a few warps; measured with clock64 checkpoints). The new kernel issues all loads
  of a step at once, keeps two query rows per block and one step of 128 keys per split: 3.4 µs plus the merge (which
  returns at once when one split holds all keys in use) at 128 keys, against 5.9 µs (kernel and merge) for
  llama.cpp's `flash_attn_ext_vec` on the same shapes.
- **Prompts on int8 tensor cores** (MMQ): block-quantized products quantize x to int8 per 32 elements once per
  fused node and multiply on `mma.sync` int8 instead of decoding the weights to f16 for cuBLASLt (which ran at
  ~105 TFLOP/s, 88% of the GPU's f16 peak with f32 accumulation, plus the decoding and the conversion of x). The
  kernels reach 70-100 TOPS on the shapes of these models (int8 peak of the GPU: ~460 TOPS with `mma.sync`;
  llama.cpp's MMQ reaches about 130 on them): with the attention and the fusions, prompts gain 1-17% (gemma-3, whose
  heads of 256 now run on the new attention kernel, 59%), and the Llama-like models stay at 0.76-0.78 of llama.cpp.
  `cuda.mmq=0` returns to the f16 path. Prompts with an f16 KV cache round q and the probabilities to
  f16 in the attention as well (one tensor-core product instead of two).
- **Precision.** Decoding is unchanged: it still multiplies f32 activations. Prompts now quantize activations like
  ii-cpu and llama.cpp: against ii-ref (f32 activations,
  dequantized weights) the logits of Qwen2.5-0.5B q4_k_m differ by a mean KL divergence of 1.6e-3 on the GPU and
  3.8e-3 on the CPU (3.4e-6 on the GPU with `cuda.mmq=0`), Qwen3-0.6B q8_0 by 1.2e-2 and 1.1e-2. Hugging Face
  models (bf16 weights) do not use MMQ: `scripts/llm_tests.py --suite nightly` on the GPU still gives logits within
  8.2e-6 of transformers, equal greedy generations and TinyLlama's perplexity 9.1393.

Left for later: the decoding products of Llama-like models read 64-72% of the memory bandwidth (llama.cpp ~75%;
matrices of few features and long rows leave the GPU short of loads in flight), the MMQ kernels at about two thirds
of llama.cpp's, the tensor-core attention of prompts (twice llama.cpp's time: scalar loads of the keys and values,
tiles of 32 keys) and f16 models' prompts (two f16 parts of x per product, for f32 precision).
