"""Lightweight FR3/Wave01 gr00t registration."""

from ruabench.runner.evaluation.policy_spec import PolicySpec

ENTRY = "policy.vla.gr00t_wave01.client:build_policy"

SPEC = PolicySpec(
    kind="vla",
    name="gr00t-wave01",
    entries={"fr3_sharpa": ENTRY},
    endpoint_env="RUABENCH_GR00T_WAVE01_ENDPOINT",
    default_endpoint="http://127.0.0.1:8786",
    protocol="ruabench.gr00t.wave01.v1",
    chunk_size=8,
    reports_model_timing=True,
    checkpoint_metadata_key="checkpoint",
)
