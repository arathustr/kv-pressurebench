# Limitations

- Simulator results are predictions, not measured hardware throughput.
- Built-in model specs are sufficient for KV-shape accounting but should be replaced by live Hugging Face config reads when exact model metadata matters.
- Synthetic traces are redistributable and deterministic, but they only approximate agent harness pressure through token morphology and planted facts.
- CPU offload and low-bit KV are simulated by explicit byte and latency assumptions. They are not backend implementations.
- Optional vLLM and TensorRT-LLM comparisons depend on platform support and should publish exact logs.

