"""Machine presets over the shared settings in configs/drivers.toml (pure Python: the job scripts and the checker read
it without JAX or f1env).

[preset.<name>] holds the machine's own values (races per step, replay sizes, track sets, steps, eval spacing). It may
also carry tables named after a shared section, [preset.<name>.tqc] or [preset.<name>.stage_b] for instance, whose keys
replace that section's keys on that machine only (one level: a key holding a table replaces the whole table). The
stages read their settings as chains of sections, each over the one before: B [stage_b]; C [stage_b] then [stage_c];
D those then [stage_d]. So one value in [preset.<name>.stage_b] sets B and C, and one in [preset.<name>.stage_c] sets
C and D.

    python -m f1sim.drivers.presets steps c a100     # stage C's environment steps with the a100 preset
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

CONFIGS = Path(__file__).resolve().parents[3] / "configs"
SECTIONS = ("tqc", "encoder", "warm_start", "stage_a", "stage_b", "stage_c", "stage_d")  # the ones a preset may override
CHAINS = {"b": ("stage_b",), "c": ("stage_b", "stage_c"), "d": ("stage_b", "stage_c", "stage_d")}  # as stage_b.STAGES


def read(configs=CONFIGS) -> dict:
    return tomllib.loads((Path(configs) / "drivers.toml").read_text())


def apply(shared: dict, name: str) -> tuple[dict, dict]:
    """(the shared settings with preset `name`'s section tables over their sections, the preset's own values)."""
    if name not in shared["preset"]:
        raise ValueError(f"no preset {name!r} in drivers.toml (have: {', '.join(shared['preset'])})")
    own = dict(shared["preset"][name])
    out = dict(shared)
    for key in [k for k, v in own.items() if isinstance(v, dict)]:
        if key not in SECTIONS:
            raise ValueError(f"preset {name!r}: [{key}] is not a section a preset can override (have: {', '.join(SECTIONS)})")
        out[key] = {**shared.get(key, {}), **own.pop(key)}
    return out, own


def stage_settings(stage: str, name: str, configs=CONFIGS) -> tuple[dict, dict]:
    """(stage `stage`'s settings as its trainer reads them, the preset's own values): stage A's [stage_a]; B-D's
    chain of sections, each over the one before."""
    shared, own = apply(read(configs), name)
    if stage == "a":
        return dict(shared["stage_a"]), own
    if stage not in CHAINS:
        raise ValueError(f"no stage {stage!r} (have: a, {', '.join(CHAINS)})")
    return {k: v for section in CHAINS[stage] for k, v in shared.get(section, {}).items()}, own


def steps(stage: str, name: str, configs=CONFIGS) -> int:
    """The stage's environment steps in all (resumes included), as the trainers take them without --steps."""
    sb, own = stage_settings(stage, name, configs)
    return int(own["steps_a"]) if stage == "a" else int(sb.get("steps", 0)) or int(own["steps_b"])


def eval_every(stage: str, name: str, configs=CONFIGS) -> int:
    """The stage's environment steps between evals, as the trainers take them without --eval-every."""
    sb, own = stage_settings(stage, name, configs)
    return int(own["eval_every"]) if stage == "a" else int(sb.get("eval_every", 0)) or int(own["eval_every_b"])


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 3 or argv[0] not in ("steps", "eval_every"):
        sys.exit("usage: python -m f1sim.drivers.presets steps|eval_every <stage a|b|c|d> <preset>")
    what, stage, name = argv
    print(steps(stage, name) if what == "steps" else eval_every(stage, name))


if __name__ == "__main__":
    main()
