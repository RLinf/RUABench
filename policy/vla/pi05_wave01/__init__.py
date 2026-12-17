"""Lightweight FR3/Wave01 pi05 registration."""

from ruabench.runner.evaluation.policy_spec import PolicySpec

ENTRY = "policy.vla.pi05_wave01.client:build_policy"

SPEC = PolicySpec(
    kind="vla",
    name="pi05-wave01",
    entries={"fr3_sharpa": ENTRY},
    endpoint_env="RUABENCH_PI05_WAVE01_ENDPOINT",
    default_endpoint="http://127.0.0.1:8787",
    protocol="ruabench.pi05.wave01.v1",
    chunk_size=8,
    reports_model_timing=True,
    checkpoint_metadata_key="checkpoint",
)
