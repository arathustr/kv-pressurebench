# Method

KV PressureBench isolates one control variable: KV residency policy.

The simulator receives deterministic trace events that contain token counts, event kinds, and planted retrieval facts. Every policy sees the same ordered events. The policy decides which tokens remain GPU-resident, which facts remain answerable, and whether additional latency is induced by offload or summarization.

The accounting formula is:

```text
bytes_per_token = layers * kv_heads * head_dim * 2 * dtype_bytes
allocated_tokens = ceil(live_tokens / block_size) * block_size
predicted_kv_bytes = allocated_tokens * batch_size * bytes_per_token * paging_overhead * policy_scale
```

The simulator reports a failure when predicted KV bytes exceed:

```text
gpu_memory_bytes - model_parameter_bytes - reserve_bytes
```

Windowed policies evict only the oldest excess tokens. If a single trace event is larger than the configured window, the simulator keeps the event tail resident instead of dropping the whole event.

Latency is a simple pressure model with an explicit cliff term above 85 percent of the available KV budget. It is not treated as ground truth; live backends are expected to report prediction error when they are available.
