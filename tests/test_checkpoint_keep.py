"""Checkpoint history: each stage keeps its last KEEP_EVALS (30) evals and its last 5 bests (user, 2026-11-25, 2026-12-14)."""
import os

import jax.numpy as jnp

from f1sim import checkpoint as ck


def test_save_eval_keeps_the_last_evals_and_bests(tmp_path):
    bests = {0, 50, 150, 200, 300, 350, 500, 600}
    total = ck.KEEP_EVALS + 5
    for k in range(total):
        n = k * 50
        ck.save_eval(tmp_path, n, {"w": jnp.full(3, float(n))}, {"env_steps": n}, n in bests)
    steps = lambda d, pre: sorted(int(p.stem.split("-")[1]) for p in (tmp_path / d).glob(f"{pre}-*.npz"))
    assert steps("evals", "eval") == [n * 50 for n in range(5, total)]
    assert steps("bests", "best") == [200, 300, 350, 500, 600]
    last = (total - 1) * 50
    assert ck.meta(tmp_path / "latest.npz")["env_steps"] == last and ck.meta(tmp_path / "best.npz")["env_steps"] == 600
    assert os.path.samefile(tmp_path / "latest.npz", tmp_path / "evals" / f"eval-{last}.npz")  # a link, no extra disk
    ck.save(tmp_path / "latest.npz", {"w": jnp.zeros(3)}, {"env_steps": 999})  # the end-of-run save
    assert ck.meta(tmp_path / "evals" / f"eval-{last}.npz")["env_steps"] == last  # ... leaves the eval's own file alone
