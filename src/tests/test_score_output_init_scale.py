"""model.score_output_init_scale: the last layer of every score network starts scaled (opt-in; 1 = unchanged)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from sb_pomdp.config import ConfigError, load_config
from sb_pomdp.envs import make_model_env
from sb_pomdp.train import model_for_environment

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "trysvgdlight2_mirror2_tf-svgd.json"


def _model(scale: float | None, seed: int = 13):
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    model_config = dict(cfg["model"], belief_cuda_graphs=False, belief_compile="off")
    if scale is not None:
        model_config["score_output_init_scale"] = scale
    env_config = {"name": "mountain_hike", **cfg["environment"]["tasks"]["mountain_hike"]}
    torch.manual_seed(seed)
    env = make_model_env("mountain_hike", env_config, 0, model_config)
    return model_for_environment(env, model_config, torch.device("cpu"))


def _last_linear_names(model) -> set[str]:
    names = set()
    for network in ("initial_energy", "observation_energy", "transition_energy"):
        module = getattr(model.belief, network)
        if module is None:
            continue
        last = [name for name, layer in module.named_modules() if isinstance(layer, torch.nn.Linear)][-1]
        names |= {f"belief.{network}.{last}.weight", f"belief.{network}.{last}.bias"}
    return names


def test_default_and_one_are_the_usual_initialisation() -> None:
    a, b = _model(None).state_dict(), _model(1.0).state_dict()
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_small_scale_touches_only_the_last_score_layers() -> None:
    base, small = _model(None).state_dict(), _model(0.01).state_dict()
    scaled = _last_linear_names(_model(None))
    assert len(scaled) == 6                                   # initial, observation and transition networks
    for name in base:
        if name in scaled:
            assert torch.allclose(small[name], 0.01 * base[name])
        else:
            assert torch.equal(small[name], base[name]), name    # no extra random numbers were drawn


@pytest.mark.parametrize("bad", [0.0, -1.0, 11.0, True, "0.01"])
def test_invalid_scale_is_rejected(bad) -> None:
    with pytest.raises(ConfigError):
        load_config("config/local.json").with_overrides({"model.score_output_init_scale": bad})


def test_kan_score_networks_are_rejected() -> None:
    with pytest.raises(ConfigError):
        load_config("config/local.json").with_overrides(
            {"model.score_output_init_scale": 0.01, "model.energy_network_kind": "kan"}
        )
