# ii

An efficient, embeddable C++ library for neural network inference (first and foremost) and training.

- **Runs everywhere** — from weak CPUs without a GPU to discrete accelerators; Windows, Linux, macOS, Android.
  One binary for any x86-64 / ARM64 CPU: SIMD kernels for every instruction set level, chosen at run time.
- **Chooses the backend itself** — own backends (`ii-cpu`, `ii-cuda`, `ii-vulkan`, …) and third-party ones
  (TensorRT, ONNX Runtime, OpenVINO, CoreML), based on cost, memory and transfers; splits a model across devices
  automatically.
- **Correct by construction** — the reference backend `ii-ref` and differential tests for every fast path.
- **Easy to embed** — zero mandatory dependencies, no global state, stable C ABI.
- **Formats** — GGUF, safetensors, ONNX, native `.ii`.
- **Language models** — llama, qwen2/3, gemma 1/2/3, phi3 from GGUF (llama.cpp quantizations used in place) or
  Hugging Face safetensors; own tokenizers, chat templates and sampling.
- **`ii` CLI** — `info`, `run`, `generate`, `chat`, `bench`, `perplexity`, `inspect`, `quantize`, `tokenize`.

## Example

```cpp
#include <ii/ii.h>

auto context = ii::Context::create().value();
ii::GraphBuilder b("mlp");
ii::Var x = b.input("x", ii::DType::kF32, {"N", 4});              // symbolic batch size
ii::Var h = ii::relu(ii::linear(x, b.constant(w1), b.constant(b1)));
b.output("probabilities", ii::softmax(ii::linear(h, b.constant(w2))));

auto program = ii::Model::from_builder(context, std::move(b)).value().compile().value();
auto session = program.new_session().value();
auto outputs = session.run({{"x", batch}}).value();
```

ONNX models load directly — `ii::Model::load(context, "yolov8n.onnx")` — and from the command line:

```sh
ii run resnet50.onnx --input data=cat.jpg --mean 0.485,0.456,0.406 --std 0.229,0.224,0.225 --top 5
ii run bert.onnx --inputs inputs.npz --save-outputs outputs.npz
ii bench yolov8n.onnx
ii_example_yolo yolov8n.onnx bus.jpg result.jpg        # examples/yolo: detection with NMS, boxes drawn
```

More: [examples/](examples) (C++ and C), `ii inspect model.onnx`, `ii run model.onnx --profile trace.json`, `ii ops`.

Language models (GGUF files as published for llama.cpp, or Hugging Face model directories):

```cpp
auto llm  = ii::llm::Llm::load(context, "qwen2.5-0.5b-instruct-q4_k_m.gguf").value();
auto chat = llm.new_chat({.temperature = 0.7f}).value();
chat.send("Hi! Who are you?", [](std::string_view piece) { std::cout << piece << std::flush; return true; });
```

```sh
ii chat Llama-3.2-1B-Instruct-Q4_K_M.gguf
ii generate Qwen3-0.6B-Q8_0.gguf --chat -p "Name three planets." --temp 0
ii bench tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --llm -p 512 -n 128      # prompt / generation tokens per second
ii perplexity models/TinyLlama-1.1B-Chat-v1.0 -f wiki.test.raw            # a Hugging Face directory works too
ii quantize model-f16.gguf model-q4_k_m.gguf --type q4_k_m
```

## Build

```sh
cmake --workflow --preset linux-gcc-release        # or windows-msvc-release, macos-clang-release, ...
./build/linux-gcc/bin/Release/ii info --roofline
```

Details: [building guide](docs/guides/building.md), [contributing](CONTRIBUTING.md).

> Status: stages 0 (foundation), 1 (tensors, IR, OpSet v1, the reference backend `ii-ref`, runtime, C++ and C
> APIs), 2 (the optimized CPU backend `ii-cpu`: SIMD for generic / AVX2 / AVX-512 / NEON, GEMM on par with
> OpenBLAS, operation fusion, profiler, Android), 3 (ONNX import, convolutions, `.npy`/`.npz`, images in the CLI,
> YOLOv8 example, model tests against ONNX Runtime) and 4 (language models: GGUF and safetensors, quantized kernels
> for AVX2 / AVX-VNNI / NEON dot products, KV cache, tokenizers, chat templates, `ii generate` / `chat` /
> `perplexity` / `quantize`, results checked against transformers) and 5 (several backends: the device planner with
> automatic layer offload, backend plugins with a C ABI, the CUDA backend `ii-cuda` for ONNX models and language
> models, the TensorRT plugin, page-locked and device-resident inputs and outputs) are implemented. See
> [architecture](docs/architecture.md), [OpSet reference](docs/opset.md), [roadmap](docs/roadmap.md) (in Russian),
> [testing and benchmarks](docs/testing-and-benchmarks.md),
> [CI/CD](docs/ci.md), [adding an operation](docs/guides/adding-an-op.md),
> [adding a language model architecture](docs/guides/adding-an-llm-architecture.md).

## License

[MIT](LICENSE)
