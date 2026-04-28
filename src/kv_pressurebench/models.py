from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

GIB = 1024**3


@dataclass(frozen=True)
class ModelSpec:
    """Minimal model configuration required for KV accounting."""

    name: str
    layers: int
    attention_heads: int
    kv_heads: int
    head_dim: int
    dtype_bytes: int = 2
    parameter_bytes: int = 0
    source: str = "built-in"

    @property
    def kv_bytes_per_token(self) -> int:
        return self.layers * self.kv_heads * self.head_dim * 2 * self.dtype_bytes

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["kv_bytes_per_token"] = self.kv_bytes_per_token
        return data


@dataclass(frozen=True)
class HardwareSpec:
    name: str = "NVIDIA GeForce RTX 4060 Ti"
    gpu_memory_gb: float = 16.0
    reserve_gb: float = 2.0
    cpu_offload_bandwidth_gbps: float = 24.0

    @property
    def gpu_memory_bytes(self) -> int:
        return int(self.gpu_memory_gb * GIB)

    @property
    def reserve_bytes(self) -> int:
        return int(self.reserve_gb * GIB)

    def available_kv_bytes(self, model: ModelSpec) -> int:
        return max(0, self.gpu_memory_bytes - model.parameter_bytes - self.reserve_bytes)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["gpu_memory_bytes"] = self.gpu_memory_bytes
        data["reserve_bytes"] = self.reserve_bytes
        return data


MODEL_SPECS: dict[str, ModelSpec] = {
    "tiny-agent-transformer": ModelSpec(
        name="tiny-agent-transformer",
        layers=12,
        attention_heads=8,
        kv_heads=8,
        head_dim=64,
        dtype_bytes=2,
        parameter_bytes=512 * 1024**2,
        source="synthetic CI/smoke model",
    ),
    "qwen2p5-1p5b-instruct": ModelSpec(
        name="qwen2p5-1p5b-instruct",
        layers=28,
        attention_heads=12,
        kv_heads=2,
        head_dim=128,
        dtype_bytes=2,
        parameter_bytes=int(3.1 * GIB),
        source="built-in approximation from public HF config fields",
    ),
    "qwen2p5-3b-instruct": ModelSpec(
        name="qwen2p5-3b-instruct",
        layers=36,
        attention_heads=16,
        kv_heads=2,
        head_dim=128,
        dtype_bytes=2,
        parameter_bytes=int(6.2 * GIB),
        source="built-in approximation from public HF config fields",
    ),
    "llama-7b-gqa-sim": ModelSpec(
        name="llama-7b-gqa-sim",
        layers=32,
        attention_heads=32,
        kv_heads=8,
        head_dim=128,
        dtype_bytes=2,
        parameter_bytes=int(13.5 * GIB),
        source="synthetic 7B-class GQA simulator only",
    ),
}


def get_model_spec(name: str | None) -> ModelSpec:
    key = (name or "qwen2p5-1p5b-instruct").lower()
    if key in MODEL_SPECS:
        return MODEL_SPECS[key]
    if name in MODEL_SPECS:
        return MODEL_SPECS[name]
    raise KeyError(f"unknown built-in model spec: {name!r}")


def model_spec_from_hf_config(config: Any, *, dtype_bytes: int = 2, parameter_bytes: int = 0) -> ModelSpec:
    """Build a ModelSpec from a Hugging Face config-like object.

    The function accepts either a dict or an object with attributes. It does not
    import transformers, so the simulator remains dependency-light.
    """

    def read(*names: str, default: Any = None) -> Any:
        for name in names:
            if isinstance(config, dict) and name in config:
                return config[name]
            if hasattr(config, name):
                return getattr(config, name)
        return default

    layers = int(read("num_hidden_layers", "n_layer"))
    attention_heads = int(read("num_attention_heads", "n_head"))
    kv_heads = int(read("num_key_value_heads", "num_kv_heads", default=attention_heads))
    hidden_size = int(read("hidden_size", "n_embd"))
    head_dim = int(read("head_dim", default=hidden_size // attention_heads))
    name = str(read("_name_or_path", "model_type", default="hf-config"))
    return ModelSpec(
        name=name,
        layers=layers,
        attention_heads=attention_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        dtype_bytes=dtype_bytes,
        parameter_bytes=parameter_bytes,
        source="hf-config",
    )


@dataclass(frozen=True)
class BenchPreset:
    name: str
    model_key: str
    traces: tuple[str, ...]
    trace_scale: str
    block_size: int = 16
    batch_size: int = 1
    paging_overhead: float = 1.08
    generation_tokens: int = 64
    base_tpot_ms: float = 8.0
    tpot_ms_per_1k_kv_tokens: float = 0.18
    stall_tpot_ms: float = 250.0
    hardware: HardwareSpec = HardwareSpec()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["hardware"] = self.hardware.to_dict()
        return data


PRESETS: dict[str, BenchPreset] = {
    "tiny-ci": BenchPreset(
        name="tiny-ci",
        model_key="tiny-agent-transformer",
        traces=("code-repair-loop",),
        trace_scale="tiny",
        generation_tokens=16,
        base_tpot_ms=4.0,
        tpot_ms_per_1k_kv_tokens=0.08,
        stall_tpot_ms=1000.0,
    ),
    "rtx4060ti-smoke": BenchPreset(
        name="rtx4060ti-smoke",
        model_key="qwen2p5-1p5b-instruct",
        traces=(
            "code-repair-loop",
            "browser-tool-loop",
            "retrieval-heavy-loop",
            "log-analysis-loop",
        ),
        trace_scale="smoke",
    ),
    "rtx4060ti-pressure": BenchPreset(
        name="rtx4060ti-pressure",
        model_key="llama-7b-gqa-sim",
        traces=(
            "code-repair-loop",
            "browser-tool-loop",
            "retrieval-heavy-loop",
            "log-analysis-loop",
        ),
        trace_scale="smoke",
        base_tpot_ms=12.0,
        tpot_ms_per_1k_kv_tokens=0.28,
    ),
    "rtx4060ti-live": BenchPreset(
        name="rtx4060ti-live",
        model_key="qwen2p5-1p5b-instruct",
        traces=("code-repair-loop",),
        trace_scale="tiny",
        generation_tokens=64,
    ),
    "rtx4060ti-vllm": BenchPreset(
        name="rtx4060ti-vllm",
        model_key="qwen2p5-1p5b-instruct",
        traces=("code-repair-loop", "retrieval-heavy-loop"),
        trace_scale="tiny",
        generation_tokens=64,
    ),
}


def get_preset(name: str) -> BenchPreset:
    try:
        return PRESETS[name]
    except KeyError as exc:
        valid = ", ".join(sorted(PRESETS))
        raise KeyError(f"unknown preset {name!r}; valid presets: {valid}") from exc
