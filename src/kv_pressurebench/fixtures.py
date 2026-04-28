from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class TraceEvent:
    event_id: str
    trace_name: str
    index: int
    kind: str
    tokens: int
    fact_id: str | None = None
    content_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TraceFixture:
    name: str
    seed: int
    scale: str
    events: tuple[TraceEvent, ...]
    facts: tuple[str, ...]

    @property
    def total_tokens(self) -> int:
        return sum(event.tokens for event in self.events)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "seed": self.seed,
            "scale": self.scale,
            "total_tokens": self.total_tokens,
            "facts": list(self.facts),
            "events": [event.to_dict() for event in self.events],
        }

    def stable_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))


_RECIPES: dict[str, dict[str, int]] = {
    "code-repair-loop": {
        "steps_tiny": 5,
        "steps_smoke": 22,
        "tool_min": 280,
        "tool_max": 1100,
        "assistant_min": 64,
        "assistant_max": 180,
        "user_min": 48,
        "user_max": 140,
    },
    "browser-tool-loop": {
        "steps_tiny": 4,
        "steps_smoke": 20,
        "tool_min": 360,
        "tool_max": 1500,
        "assistant_min": 50,
        "assistant_max": 150,
        "user_min": 32,
        "user_max": 110,
    },
    "retrieval-heavy-loop": {
        "steps_tiny": 5,
        "steps_smoke": 24,
        "tool_min": 520,
        "tool_max": 1900,
        "assistant_min": 44,
        "assistant_max": 130,
        "user_min": 40,
        "user_max": 120,
    },
    "log-analysis-loop": {
        "steps_tiny": 4,
        "steps_smoke": 18,
        "tool_min": 700,
        "tool_max": 2600,
        "assistant_min": 40,
        "assistant_max": 120,
        "user_min": 36,
        "user_max": 100,
    },
}


def available_traces() -> tuple[str, ...]:
    return tuple(sorted(_RECIPES))


def _hash(*parts: object) -> str:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _event(
    events: list[TraceEvent],
    trace_name: str,
    kind: str,
    tokens: int,
    *,
    seed: int,
    fact_id: str | None = None,
) -> None:
    index = len(events)
    events.append(
        TraceEvent(
            event_id=f"{trace_name}:{index:04d}:{kind}",
            trace_name=trace_name,
            index=index,
            kind=kind,
            tokens=max(1, int(tokens)),
            fact_id=fact_id,
            content_hash=_hash(trace_name, seed, index, kind, tokens, fact_id or ""),
        )
    )


def generate_fixture(name: str, *, seed: int = 13, scale: str = "smoke") -> TraceFixture:
    if name not in _RECIPES:
        valid = ", ".join(available_traces())
        raise KeyError(f"unknown trace fixture {name!r}; valid traces: {valid}")
    if scale not in {"tiny", "smoke"}:
        raise ValueError("scale must be 'tiny' or 'smoke'")

    recipe = _RECIPES[name]
    rng = random.Random(f"{name}:{seed}:{scale}")
    steps = recipe[f"steps_{scale}"]
    events: list[TraceEvent] = []
    facts = (
        f"{name}:early-fact",
        f"{name}:middle-fact",
        f"{name}:late-fact",
    )
    fact_steps = {
        max(0, steps // 12): facts[0],
        max(1, steps // 2): facts[1],
        max(2, int(steps * 0.82)): facts[2],
    }

    _event(events, name, "system", 220 if scale == "smoke" else 96, seed=seed)
    _event(events, name, "user", 160 if scale == "smoke" else 64, seed=seed)

    for step in range(steps):
        _event(
            events,
            name,
            "tool",
            rng.randint(recipe["tool_min"], recipe["tool_max"]),
            seed=seed,
        )
        if step in fact_steps:
            _event(events, name, "fact", 48, seed=seed, fact_id=fact_steps[step])
        _event(
            events,
            name,
            "assistant",
            rng.randint(recipe["assistant_min"], recipe["assistant_max"]),
            seed=seed,
        )
        if step in {max(1, steps // 3), max(2, (2 * steps) // 3), steps - 1}:
            target = facts[0] if step < steps // 2 else (facts[1] if step < steps - 1 else facts[2])
            _event(events, name, "probe", 32, seed=seed, fact_id=target)
        _event(
            events,
            name,
            "user",
            rng.randint(recipe["user_min"], recipe["user_max"]),
            seed=seed,
        )

    return TraceFixture(name=name, seed=seed, scale=scale, events=tuple(events), facts=facts)

