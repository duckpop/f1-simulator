"""Machine presets over the shared settings (f1sim.drivers.presets): pure Python, no JAX or f1env."""

import pytest

from f1sim.drivers import presets


def test_a_preset_table_replaces_its_sections_keys_on_that_machine_only():
    shared = presets.read()
    over, own = presets.apply(shared, "a100")
    assert over["tqc"]["batch"] == 2048 and shared["tqc"]["batch"] == 512  # the laptop's stays
    assert over["tqc"]["n_step"] == shared["tqc"]["n_step"] == 5  # what the preset doesn't name stays
    assert over["stage_b"]["replay"] == 100_000_000 and over["stage_b"]["lr"] == shared["stage_b"]["lr"]
    assert not any(isinstance(v, dict) for v in own.values())  # the tables are out of the preset's own values
    laptop, _ = presets.apply(shared, "laptop")
    assert laptop["tqc"] == shared["tqc"] and laptop["stage_b"] == shared["stage_b"]


def test_stage_b_values_set_b_and_c_and_stage_c_values_c_and_d():
    assert [presets.steps(s, "a100") for s in "abcd"] == [10_000_000, 10_000_000, 5_000_000, 5_000_000]
    assert [presets.eval_every(s, "a100") for s in "abcd"] == [500_000, 250_000, 100_000, 100_000]
    assert [presets.steps(s, "laptop") for s in "abcd"] == [400_000, 200_000, 200_000, 200_000]
    assert presets.stage_settings("c", "a100")[0]["replay"] == 100_000_000  # B's, read first


def test_unknown_presets_and_tables_are_refused(tmp_path):
    with pytest.raises(ValueError, match="no preset"):
        presets.apply(presets.read(), "nowhere")
    text = (presets.CONFIGS / "drivers.toml").read_text() + "\n[preset.a100.stage_x]\nsteps = 1\n"
    (tmp_path / "drivers.toml").write_text(text)
    with pytest.raises(ValueError, match="stage_x"):
        presets.apply(presets.read(tmp_path), "a100")


def test_the_stage_chains_match_the_trainer():
    stage_b = pytest.importorskip("f1sim.drivers.stage_b")  # needs JAX and f1env
    assert {k: st.sections for k, st in stage_b.STAGES.items()} == presets.CHAINS
