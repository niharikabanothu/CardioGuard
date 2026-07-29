import pytest

from cardioguard.config import DEFAULT_CONFIG, load_config


def test_default_config_loads_with_expected_keys():
    cfg = load_config()
    assert DEFAULT_CONFIG.exists()
    for key in ("seed", "data", "model", "train", "eval", "robustness", "gradcam"):
        assert key in cfg
    assert cfg["model"]["n_classes"] == 5
    assert cfg["data"]["pre_samples"] + cfg["data"]["post_samples"] > 0


def test_dotted_overrides_are_typed_not_strings():
    cfg = load_config(None, ["train.epochs=3", "train.lr=0.01", "train.sampler=none"])
    assert cfg["train"]["epochs"] == 3
    assert cfg["train"]["lr"] == pytest.approx(0.01)
    assert cfg["train"]["sampler"] == "none"


def test_override_can_create_a_new_nested_key():
    cfg = load_config(None, ["extra.nested.value=7"])
    assert cfg["extra"]["nested"]["value"] == 7


def test_malformed_override_raises():
    with pytest.raises(ValueError):
        load_config(None, ["train.epochs"])


def test_default_severities_cover_the_full_sweep():
    cfg = load_config()
    assert cfg["robustness"]["severities"] == [1, 2, 3, 4, 5]
    assert set(cfg["robustness"]["corruptions"]) == {
        "electrode_noise",
        "baseline_wander",
        "powerline_50hz",
    }
