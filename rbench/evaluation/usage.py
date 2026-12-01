# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Per-trial token accounting from model requests or authoritative SDK totals."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from json import dumps
from threading import Lock
from typing import Any, Iterator

_current = ContextVar("rbench_token_ledger", default=None)

METHOD_KINDS = ("agent", "vla", "wam", "baseline", "unclassified")
_VLA_FACTORIES = {
    "policy.gr00t.client:create",
    "policy.openvla_oft.client:create",
    "policy.pi05.adapter:build_policy",
}


def resolve_method_kind(declared=None, *, method=None, factory=None, controller=None):
    """Resolve explicit registration, shipped adapters and legacy method names."""
    if callable(factory):
        factory = f"{getattr(factory, '__module__', '')}:{getattr(factory, '__qualname__', '')}"
    known_factory = factory in _VLA_FACTORIES or method in _VLA_FACTORIES
    if declared is not None:
        if declared not in METHOD_KINDS:
            raise ValueError(f"Unknown evaluation method kind {declared!r}")
        if known_factory and declared != "vla":
            raise ValueError(f"A registered VLA factory is incompatible with {declared!r}")
        return declared
    if known_factory:
        return "vla"
    name = (method or "").lower().replace("_", "-").split("/", 1)[0]
    name = name.removesuffix("-offline").removesuffix("-realtime")
    if name in {"agent", "agentic", "rpent"}:
        return "agent"
    if name in {"vla", "direct-vla", "gr00t", "openvla-oft", "pi05", "pi0.5", "π0.5"}:
        return "vla"
    if name in {"wam", "direct-wam"}:
        return "wam"
    if name in {"expert", "none", "passive", "baseline"} or (
        method is None and controller in {"expert", "none"}
    ):
        return "baseline"
    return "unclassified"


def unmetered_token_status(method_kind):
    """Only a known non-agent method can declare token metering inapplicable."""
    return "unclassified" if method_kind == "unclassified" else "-"


def _request_key(entry):
    return entry.get("provider"), entry.get("module"), entry.get("request_id")


def _entry_coverage(input_tokens, output_tokens, coverage):
    counters = (input_tokens, output_tokens)
    if any(v is not None and (type(v) is not int or v < 0) for v in counters):
        raise ValueError("token counts must be nonnegative integers or None")
    if coverage is None:
        coverage = ("unknown", "partial", "complete")[sum(v is not None for v in counters)]
    if coverage not in {"complete", "partial", "unknown", "not_applicable"}:
        raise ValueError(f"invalid token coverage {coverage!r}")
    if coverage == "partial" and all(v is None for v in counters):
        raise ValueError("partial token coverage requires an observed counter")
    if coverage == "complete" and None in counters:
        raise ValueError("complete token coverage requires both counters")
    if coverage in {"not_applicable", "unknown"} and any(v is not None for v in counters):
        raise ValueError(f"{coverage} token coverage cannot have counters")
    return coverage


def _coverage(levels):
    levels = set(levels)
    applicable = levels - {"not_applicable"}
    if not applicable:
        return "not_applicable" if levels else "unknown"
    return applicable.pop() if len(applicable) == 1 else "partial"


def imported_usage(ledger):
    """Validate one episode and collapse repeated exports of the same request."""
    declared = ledger["coverage"]
    allowed = {"complete", "partial", "unknown", "not_applicable"}
    if declared not in allowed:
        raise ValueError(f"Unknown token coverage {declared!r}")
    entries, levels, seen = [], [], {}
    anonymous_measured = False
    measured = 0
    for entry in ledger["entries"]:
        if not isinstance(entry, Mapping):
            raise ValueError("Agent token ledger entries must be objects")
        inputs, outputs = entry.get("input_tokens"), entry.get("output_tokens")
        observed = inputs is not None or outputs is not None
        level = entry.get("coverage")
        # Early exports could label unobserved requests as partial.
        if level == "partial" and not observed:
            level = "unknown"
        level = _entry_coverage(inputs, outputs, level)
        key = _request_key(entry)
        if any(label is not None and not isinstance(label, str) for label in key):
            raise ValueError("Token request labels must be strings")
        if key[2] is not None:
            if not key[2].strip():
                raise ValueError("Token request_id must be nonempty")
            if key in seen:
                if seen[key] != entry:
                    raise ValueError(f"Conflicting token snapshots for request {key!r}")
                continue
            seen[key] = entry
        elif observed:
            anonymous_measured = True
        measured += observed
        entries.append(entry)
        levels.append(level)
    if anonymous_measured and measured > 1:
        raise ValueError("Multiple measured token entries require request_id")
    coverage = _coverage(levels)
    if declared in {"unknown", "not_applicable"} and coverage in {"partial", "complete"}:
        raise ValueError(f"Unexpected token counts with {declared} coverage")
    # Older exporters could signal a missing request only on the episode.
    if declared == "partial" and coverage == "complete":
        coverage = "partial"
    return entries, coverage


class TokenLedger:
    """Collect model-native usage without converting between tokenizers or modalities."""

    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled = enabled
        self._entries: dict[tuple[str | None, str, str], dict[str, Any]] = {}
        self._lock = Lock()

    def record_usage(
        self,
        *,
        request_id: str,
        model: str,
        module: str,
        stage: str,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        coverage: str | None = None,
        granularity: str = "request",
        status: str = "completed",
        provider: str | None = None,
        modality: str | None = None,
        tokenizer: str | None = None,
        raw_usage: Mapping[str, Any] | None = None,
    ) -> None:
        """Record an attempt or replace its previous cumulative snapshot.

        Args:
            request_id: Stable identifier within the module and provider. Use a
                distinct ID for each retry or independently reported session.
            model: Actual model identifier when available, otherwise "unknown".
            module: Caller such as planner, perception or action_model.
            stage: Trial stage such as planning or recovery. Use online_unattributed
                when a session total spans stages.
            input_tokens: Inclusive normalized input. None denotes unavailable.
            output_tokens: Inclusive normalized output. None denotes unavailable.
            coverage: complete, partial, unknown or not_applicable. Defaults to
                coverage of the observed input and output fields.
            granularity: request for one model request or session for an SDK total.
            status: Attempt outcome, independent of whether usage is available.
            provider: Provider or SDK reporting the usage.
            modality: Model-native token modality when it can be distinguished.
            tokenizer: Model-native tokenizer identity/version when known.
            raw_usage: JSON-compatible source counters and provider-specific breakdowns.
        """
        if not self.enabled:
            return
        if not request_id or not model or not module or not stage:
            raise ValueError("token entries require request_id, model, module and stage")
        if granularity not in {"request", "session"}:
            raise ValueError("token granularity must be request or session")
        coverage = _entry_coverage(input_tokens, output_tokens, coverage)
        # Reject invalid external payloads at ingestion instead of losing the
        # whole episode when the recorder publishes its JSON artifact.
        raw = deepcopy(dict(raw_usage or {}))
        if raw:
            dumps(raw, allow_nan=False)
        entry = {
            "request_id": request_id,
            "model": model,
            "module": module,
            "stage": stage,
            "granularity": granularity,
            "status": status,
            "provider": provider,
            "modality": modality,
            "tokenizer": tokenizer,
            "coverage": coverage,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "raw_usage": raw,
        }
        with self._lock:
            self._entries[_request_key(entry)] = entry

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready ledger; an empty ledger has unknown coverage."""
        if not self.enabled:
            return {"coverage": "not_applicable", "entries": []}
        with self._lock:
            entries = deepcopy(list(self._entries.values()))
        return {"coverage": _coverage(e["coverage"] for e in entries), "entries": entries}


@contextmanager
def capture_usage(*, enabled: bool = True) -> Iterator[TokenLedger]:
    """Scope usage to one policy invocation, including asyncio/to_thread clients."""
    ledger = TokenLedger(enabled=enabled)
    token = _current.set(ledger)
    try:
        yield ledger
    finally:
        _current.reset(token)


def record_model_usage(**entry) -> None:
    """Report a request or cumulative SDK snapshot from inside a policy factory."""
    ledger = _current.get()
    if ledger is None:
        raise RuntimeError("no active RBench policy call; use env.record_model_usage for SDK runs")
    ledger.record_usage(**entry)
