"""comparison.continuous_policy_kind: one continuous policy for every method (opt-in)."""

from __future__ import annotations

import pytest

from sb_pomdp.compare import _method_config
from sb_pomdp.config import ConfigError, load_config

PER_METHOD = {
    "score_transformer": "diffusion",
    "score_gaussian": "gaussian",
    "gru": "diffusion",
    "rnn": "diffusion",
    "particle_filter": "diffusion",
    "oracle_state": "gaussian",
    "observation_mlp": "gaussian",
}


def test_default_keeps_the_per_method_policy() -> None:
    config = load_config("config/local.json")
    assert config.to_dict()["comparison"]["continuous_policy_kind"] is None
    for method, kind in PER_METHOD.items():
        shard = _method_config(config, method, "masked_pendulum", 3, "full")
        assert shard["model"]["continuous_policy_kind"] == kind, method


@pytest.mark.parametrize("kind", ["gaussian", "diffusion"])
def test_override_applies_to_every_method(kind: str) -> None:
    config = load_config("config/local.json").with_overrides({"comparison.continuous_policy_kind": kind})
    for method in PER_METHOD:
        shard = _method_config(config, method, "masked_pendulum", 3, "full")
        assert shard["model"]["continuous_policy_kind"] == kind, method
        assert shard["comparison"]["continuous_policy_kind"] == kind


def test_override_keeps_the_other_method_settings() -> None:
    base = load_config("config/local.json")
    forced = base.with_overrides({"comparison.continuous_policy_kind": "gaussian"})
    for method in ("score_transformer", "gru", "particle_filter"):
        plain = _method_config(base, method, "masked_pendulum", 3, "full").to_dict()
        other = _method_config(forced, method, "masked_pendulum", 3, "full").to_dict()
        plain["model"].pop("continuous_policy_kind")
        other["model"].pop("continuous_policy_kind")
        plain["comparison"].pop("continuous_policy_kind")
        other["comparison"].pop("continuous_policy_kind")
        assert plain == other, method


def test_invalid_kind_is_rejected() -> None:
    with pytest.raises(ConfigError):
        load_config("config/local.json").with_overrides({"comparison.continuous_policy_kind": "beta"})
