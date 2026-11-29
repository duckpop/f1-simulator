import pytest

from f1sim.drivers import rewards
from f1sim.drivers.config import CONFIGS, PROFILES, load


@pytest.mark.parametrize("preset", ["laptop", "cluster", "a100"])
def test_every_profile_loads(preset):
    for p in PROFILES:
        s = load(p, preset)
        assert s.tqc.obs_dim == 188 and s.tqc.act_dim == 5 and s.tqc.critics * s.tqc.quantiles == 125


def test_the_a100_preset_sets_its_own_batch_and_stage_values():
    laptop, a100 = load("middle", "laptop"), load("middle", "a100")
    assert (laptop.tqc.batch, a100.tqc.batch) == (512, 2048) and laptop.tqc.n_step == a100.tqc.n_step == 5
    assert (laptop.env.races, a100.env.races) == (64, 256)
    assert (laptop.stage_b["replay"], a100.stage_b["replay"]) == (4_000_000, 100_000_000)
    assert a100.stage_c["steps"] == 5_000_000 and "tqc" not in a100.preset  # the tables went to their sections


def test_profiles_match_the_spec():
    spec = {  # d, H0, gamma, (overtake, place lost, holding, inside line, tyre wear, smoothness, car close, wall close);
        # tyre wear 0.3 for the racing profiles since the tyre recalibration (2026-11-22)
        "middle": (2, -2.0, 0.994, (1, 1, 1, 0, 0.3, 1, 1, 1)),
        "aggressive": (1, -1.5, 0.990, (2, 0.6, 0.5, 0, 0.3, 0.5, 0.5, 1)),
        "smooth": (3, -2.5, 0.994, (0.5, 1, 0.5, 0, 6, 1.5, 1.5, 1.5)),
        "defensive": (2, -2.0, 0.992, (0.5, 1.8, 2, 1, 0.3, 1, 2, 1.5)),
    }
    for name, (d, h0, gamma, mult) in spec.items():
        s = load(name)
        assert (s.tqc.drop, s.tqc.target_entropy, s.tqc.gamma) == (d, h0, gamma)
        assert tuple(s.styles[k] for k in rewards.STYLES) == mult


def test_a_profile_can_replace_base_values():
    crash = rewards.TERMS.index("crash")
    s = {p: load(p) for p in PROFILES}
    assert all(x.reward_scale == 0.1 for x in s.values())
    base = {p: round(float(x.weights[crash]) / x.reward_scale) for p, x in s.items()}  # the weights include the scale
    assert base == {"middle": -2500, "aggressive": -2000, "smooth": -2500, "defensive": -3000}
    assert not load("middle").env.race.respawn  # a crashed car is out for the rest of its race


def test_unknown_reward_terms_are_refused(tmp_path):
    (tmp_path / "profiles").mkdir()
    (tmp_path / "drivers.toml").write_text((CONFIGS / "drivers.toml").read_text())
    (tmp_path / "profiles" / "smooth.toml").write_text((CONFIGS / "profiles" / "smooth.toml").read_text() + "crashes = -1.0\n")
    with pytest.raises(ValueError, match="unknown reward terms"):
        load("smooth", configs=tmp_path)
