from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from f1env.race import OUT, RACING, WRECK
from f1sim import replay as rp
from f1sim.drivers import env as de


@pytest.fixture(scope="module")
def started(bank):
    cfg = de.EnvConfig(races=3, cars=1, decide_every=1)  # one physics step per step: the counts below are 20 Hz
    st, obs = jax.jit(partial(de.reset, cfg=cfg))(bank, jax.random.PRNGKey(0))
    return cfg, st, obs


def run(bank, cfg, st, actions, key=0):
    """Steps with fixed actions (steps, R, C, 5): (state, (obs, valid, end, races restarted))."""

    @jax.jit
    def go(st, actions, key):
        def body(st, x):
            a, k = x
            st, obs, out, info = de.step(bank, st, a, k, cfg)
            return st, (obs, out.valid, out.end, info["races"], st.race.status)

        return jax.lax.scan(body, st, (actions, jax.random.split(key, actions.shape[0])))

    return go(st, actions, jax.random.PRNGKey(key))


def test_reset(started):
    cfg, st, obs = started
    assert obs.shape == (3, 1, de.OBS) and de.OBS == 188
    assert np.isfinite(np.asarray(obs)).all()
    assert all(not getattr(a, "weak_type", False) for a in jax.tree.leaves(st))
    assert (np.asarray(st.race.orders.ers) == 2).all()  # ERS deploy
    assert (np.asarray(st.race.target_laps) >= 5).all()


def test_race_lengths(bank):
    tid = jnp.zeros(4000, jnp.int32)
    length = float(bank.length[0])
    full, need = int(np.ceil(305_000 / length)), int(np.ceil(de.EnvConfig().pit_km * 1000 / length))
    for share in (0.0, 0.5, 1.0):
        laps = np.asarray(de.race_laps(bank, tid, jax.random.PRNGKey(1), de.EnvConfig(pit_share=share)))
        assert laps.min() >= 5 and laps.max() <= full
        long = (laps > need).mean()
        assert abs(long - share) < 0.03
    assert np.unique(laps).size > 10


def test_lights_then_driving(bank, started):
    cfg, st, _ = started
    a = jnp.zeros((300, 3, 1, 5)).at[..., 1].set(0.5)  # half throttle, straight on
    st2, (obs, valid, end, races, status) = run(bank, cfg, st, a)
    valid = np.asarray(valid)[:, :, 0]
    assert not valid[0].any()  # on the grid, lights on
    first = valid.argmax(axis=0)
    assert (valid[-1]).all() and (first > 80).all()  # five lights, then the hold
    assert all(valid[f:, r].all() for r, f in enumerate(first))
    assert (np.asarray(st2.race.line) > np.asarray(st.race.line)).all()
    assert np.isfinite(np.asarray(obs)).all()


def test_standing_still_costs_from_lights_out(bank, started):
    """A car that stays on the grid after the lights go out pays the standstill term every step it's in control; one
    that drives off pays it only for the first moment."""
    from f1sim.drivers import rewards as rw

    cfg, st, _ = started
    k = rw.TERMS.index("standstill")

    @jax.jit
    def stood(st, throttle):
        def body(st, kk):
            a = jnp.zeros((3, 1, 5)).at[..., 1].set(throttle)
            st, _, out, _ = de.step(bank, st, a, kk, cfg)
            return st, (out.amounts[..., k], out.valid)

        return jax.lax.scan(body, st, jax.random.split(jax.random.PRNGKey(0), 300))[1]

    still, valid = (np.asarray(x)[:, :, 0] for x in stood(st, -1.0))  # throttle off
    paid = np.isclose(still, 0.05)
    assert valid.any(axis=0).all() and still[~valid].sum() == 0
    assert all(valid[:, r].sum() - paid[:, r].sum() <= 1 for r in range(3))  # every step but the stuck-out (a crash)
    going, valid = (np.asarray(x)[:, :, 0] for x in stood(st, 1.0))
    assert going.sum(axis=0).max() <= 0.3  # flat out: only the first moment off the line


def test_crash_ends_the_episode_and_the_car_rejoins(bank, started):
    cfg, st, _ = started
    a = jnp.zeros((1200, 3, 1, 5)).at[..., 0].set(1.0).at[..., 1].set(1.0)  # full lock, full throttle
    _, (_, valid, end, races, status) = run(bank, cfg, st, a)
    valid, end, status = np.asarray(valid)[:, :, 0], np.asarray(end)[:, :, 0], np.asarray(status)[:, :, 0]
    assert int(np.asarray(races).sum()) == 0  # one car, but the race goes on while it rejoins
    for r in range(3):
        t = np.flatnonzero(end[:, r] == rp.TERMINAL)
        assert t.size, "the car should crash"
        t = t[0]
        assert status[t, r] in (WRECK, OUT) and not valid[t + 1, r]
        back = t + 1 + np.flatnonzero(valid[t + 1 :, r])
        assert back.size and 95 <= back[0] - t <= 110  # ~5 s later, from the pit exit
        assert status[back[0], r] == RACING


def test_time_limit_cuts_and_restarts_the_race(bank, started):
    cfg, st, _ = started
    a = jnp.zeros((200, 3, 1, 5)).at[..., 1].set(0.3)
    st2, _ = run(bank, cfg, st, a)
    cut = st2._replace(limit=st2.limit.at[1].set(st2.race.clock[1] + 0.01))  # race 1 reaches its limit this step
    st3, (_, valid, end, races, _) = run(bank, cfg, cut, a[:1])
    assert int(np.asarray(end)[0, 1, 0]) == rp.CUT and int(np.asarray(races).sum()) == 1
    assert float(st3.race.clock[1]) < 0 and int(st3.tick[1]) == 0  # a new race on the grid
    assert float(st3.race.clock[0]) > 0 and int(st3.tick[0]) == int(st2.tick[0]) + 1  # the others carry on
    np.testing.assert_array_equal(np.asarray(end)[0, [0, 2], 0], rp.CONTINUE)


def test_qualifying_sessions(bank):
    from f1env.race import QUALIFYING

    cfg = de.EnvConfig(races=2, cars=4, quali_share=1.0, quali_s=300.0)
    st, _ = jax.jit(partial(de.reset, cfg=cfg))(bank, jax.random.PRNGKey(3))
    assert (np.asarray(st.race.session) == QUALIFYING).all() and np.isfinite(np.asarray(st.plan)).all()
    a = jnp.zeros((800, 2, 4, 5)).at[..., 1].set(0.4)
    st2, (_, valid, end, races, _) = run(bank, cfg, st, a)
    valid = np.asarray(valid)
    assert not valid[0].any()  # every car in its garage
    out = valid.argmax(axis=0)  # leaving the garage a few seconds apart, in a random order
    assert valid[-1].any() and len(np.unique(out[valid.any(axis=0)])) > 1
    assert (np.asarray(st2.race.pits.stops) == 0).all() and int(np.asarray(races).sum()) == 0


def test_mixed_sessions(bank):
    from f1env.race import QUALIFYING

    cfg = de.EnvConfig(races=200, cars=2, quali_share=0.2)
    st, _ = jax.jit(partial(de.reset, cfg=cfg))(bank, jax.random.PRNGKey(4))
    is_q = np.asarray(st.race.session) == QUALIFYING
    assert 0.1 < is_q.mean() < 0.3
    assert (np.asarray(st.race.clock)[is_q] == 0).all() and (np.asarray(st.race.clock)[~is_q] < 0).all()  # garages / lights
    assert np.isinf(np.asarray(st.plan)[~is_q]).all() and np.isfinite(np.asarray(st.plan)[is_q]).all()


def test_field_sizes(bank):
    """Each session draws its field size; the learning seats keep their share (the kept ones first), the cars taking
    part get the front grid slots, and the others are out from the start (never valid)."""
    learners = tuple(k < 16 for k in range(22))
    keep = tuple(k < 4 for k in range(22))
    cfg = de.EnvConfig(races=64, cars=22, field_sizes=(6, 12, 18, 22), learners=learners, keep=keep, race=de.RaceConfig(respawn=False))
    present = np.asarray(de.field(jax.random.PRNGKey(5), cfg))
    n = present.sum(axis=1)
    assert set(n) == {6, 12, 18, 22}
    n_learn = present[:, :16].sum(axis=1)
    assert (n_learn == np.round(n * 16 / 22)).all()
    assert present[:, :4].all()  # the kept seats always race
    st, _ = jax.jit(partial(de.reset, cfg=cfg))(bank, jax.random.PRNGKey(6))
    status = np.asarray(st.race.status)
    racing = status == RACING
    assert ((status == RACING) | (status == OUT)).all()
    assert set(racing.sum(axis=1)) <= {6, 12, 18, 22}
    st2, (_, valid, *_rest) = run(bank, cfg, st, jnp.zeros((100, 64, 22, 5)))  # 10 s: no race restarted yet
    assert not np.asarray(valid)[:, ~racing].any()
    # the cars taking part fill the front grid slots: the field reaches back only as far as its size
    grid = np.asarray(bank.grid)[np.asarray(st.race.tid)]  # (R, 22, 3)
    x, y = np.asarray(st.race.cars.x), np.asarray(st.race.cars.y)
    for r in range(8):
        d = np.hypot(x[r][racing[r], None] - grid[r, None, :, 0], y[r][racing[r], None] - grid[r, None, :, 1])
        assert d.argmin(axis=1).max() == racing[r].sum() - 1
    assert de.field(jax.random.PRNGKey(0), de.EnvConfig(races=2, cars=22)).all()  # no sizes: everyone


def test_learners_first_fills_the_field_with_frozen_cars():
    """learners_first: every learning seat races in every session, the frozen ones fill the bigger fields."""
    learners = tuple(k < 6 for k in range(22))
    cfg = de.EnvConfig(races=64, cars=22, field_sizes=(6, 12, 18, 22), learners=learners, learners_first=True)
    present = np.asarray(de.field(jax.random.PRNGKey(5), cfg))
    n = present.sum(axis=1)
    assert set(n) == {6, 12, 18, 22}
    assert present[:, :6].all()  # the 6 learners always race
    assert (present[:, 6:].sum(axis=1) == n - 6).all()  # frozen cars make up the rest


def test_spread_starts(bank):
    """A spread start puts the cars around the lap at speed, apart from each other, the lights out: they're driving
    (valid) from the first step, short of the line, and the first crossing starts lap 1."""
    cfg = de.EnvConfig(races=8, cars=12, spread_share=1.0, spread_speed=(0.6, 0.9), race=de.RaceConfig(respawn=False))
    st, obs = jax.jit(partial(de.reset, cfg=cfg))(bank, jax.random.PRNGKey(7))
    race = st.race
    assert (np.asarray(race.clock) >= np.asarray(race.lights_out)).all()
    speed = np.asarray(race.cars.vx)
    assert (speed > 5.0).all()
    length = np.asarray(bank.length)[np.asarray(race.tid)][:, None]
    line = np.asarray(race.line)
    assert ((line < 0) & (line >= -length - 1.0)).all()
    s = np.sort(np.asarray(race.s), axis=1)
    gaps = np.diff(np.concatenate([s, s[:, :1] + length], axis=1), axis=1)
    assert (gaps > 0.3 * length / 12 - 1.0).all()  # evenly spread, each moved by under a third of the spacing
    assert np.isfinite(np.asarray(obs)).all()
    a = jnp.zeros((40, 8, 12, 5)).at[..., 1].set(0.3)  # a little throttle, straight on
    _, (obs2, valid, *_rest) = run(bank, cfg, st, a)
    assert np.asarray(valid)[0].all()
    assert np.isfinite(np.asarray(obs2)).all()


def test_mid_race_and_safety_car_starts(bank):
    """Mid-race starts have laps done, at least one left and tyres worn to match; safety car starts have it on the track
    ahead of the leader and nobody a lap down; the cars run on from both, and the first partial lap isn't counted."""
    from f1env import racecontrol as rc
    from f1env import tyres as ty

    cfg = de.EnvConfig(races=32, cars=22, spread_share=1.0, mid_share=1.0, sc_share=0.5, start_tyres=(1, 1, 1), race=de.RaceConfig(respawn=False))
    st, obs = jax.jit(partial(de.reset, cfg=cfg))(bank, jax.random.PRNGKey(3))
    race = st.race
    length = np.asarray(bank.length)[np.asarray(race.tid)][:, None]
    line, km, life = np.asarray(race.line), np.asarray(race.tyres.km), np.asarray(race.tyres.life)
    done = np.floor(line / length)
    assert (done >= 0).all() and (done <= np.asarray(race.target_laps)[:, None] - 2).all()
    assert np.unique(done).size > 5
    assert (km <= line / 1000.0 + 1e-3).all() and (life > 0.14).all() and (life < 0.8).any()
    two = np.asarray(ty.two_compounds(race.tyres))
    dry = np.asarray(race.tyres.compound) != ty.WET
    assert (two == (dry & (km < line / 1000.0 - 1e-3)))[np.abs(km - line / 1000.0) > 0.01].all()

    out = np.asarray(race.sc.phase) == rc.OUT
    assert 0 < out.sum() < 32 and (np.asarray(race.sc.phase)[~out] == rc.NONE).all()
    lead = line.argmax(axis=1)
    ahead = np.mod(np.asarray(race.sc.s) - np.asarray(race.s)[np.arange(32), lead], length[:, 0])
    assert (ahead[out] > 149.0).all() and (ahead[out] < 0.51 * length[out, 0]).all()
    behind = line.max(axis=1, keepdims=True) - line
    assert (behind[out] < 0.5 * length[out]).all()
    assert (np.asarray(race.cars.vx)[out] <= 155.0 / 3.6 + 1e-3).all()
    gaps = np.diff(np.sort(line, axis=1), axis=1)
    assert gaps[out].min() > 8.0  # further apart than a car is long (5.6 m)
    no_passing = np.asarray(obs)[..., 155]
    assert (no_passing[out] == 1).all() and (no_passing[~out] == 0).all()

    a = jnp.zeros((10, 32, 22, 5)).at[..., 1].set(0.3)
    st2, (obs2, valid, *_rest) = run(bank, cfg, st, a)
    assert np.asarray(valid)[0].all() and np.isfinite(np.asarray(obs2)).all()
    assert np.asarray(valid)[-1].mean() > 0.9 and (np.asarray(st2.race.flags.warnings) == 0).all()


def test_plain_spread_starts_are_on_lap_one_with_new_tyres(bank):
    cfg = de.EnvConfig(races=8, cars=12, spread_share=1.0, race=de.RaceConfig(respawn=False))
    race = de.reset(bank, jax.random.PRNGKey(7), cfg)[0].race
    assert (np.asarray(race.line) < 0).all() and (np.asarray(race.sc.phase) == 0).all()
    assert (np.asarray(race.tyres.life) == 1).all() and (np.asarray(race.tyres.km) == 0).all() and (np.asarray(race.tyres.laps) == 0).all()


def test_sensor_noise_only_in_training(bank):
    """With sensor_noise the lidar and the cars around read within +-5% of the truth (the log-scaled lidar a bit less),
    "nobody there" stays exact, and everything else is untouched; without it the inputs are exact."""
    from f1env import observe

    clean_cfg = de.EnvConfig(races=4, cars=22, race=de.RaceConfig(respawn=False))
    noisy_cfg = clean_cfg._replace(sensor_noise=0.05)
    st, obs = jax.jit(partial(de.reset, cfg=clean_cfg))(bank, jax.random.PRNGKey(8))
    readings = observe.lidar(bank, st.race)
    clean = np.asarray(de._inputs(bank, st.race, readings, st.last, st.flags, clean_cfg, jax.random.PRNGKey(1)))
    noisy = np.asarray(de._inputs(bank, st.race, readings, st.last, st.flags, noisy_cfg, jax.random.PRNGKey(1)))
    sl = observe.slices(observe.DRIVER_LAYOUT)
    lid = slice(0, sl["lidar_barrier"].stop)
    assert not np.allclose(noisy[..., lid], clean[..., lid]) and np.abs(noisy[..., lid] - clean[..., lid]).max() < 0.02
    ahead = clean[..., sl["cars_ahead"]].reshape(4, 22, 3, 5)
    got = noisy[..., sl["cars_ahead"]].reshape(4, 22, 3, 5)
    nobody = ahead[..., 0] == 1.0
    assert (got[nobody] == ahead[nobody]).all()
    seen = ~nobody
    assert seen.any() and np.allclose(got[seen][:, :3], ahead[seen][:, :3], rtol=0.051, atol=1e-6)
    for name in ("car", "progress", "orders", "status", "tyres"):
        assert (noisy[..., sl[name]] == clean[..., sl[name]]).all()


def test_length_skew_draws_shorter_races(bank):
    tid = jnp.zeros(4000, jnp.int32)
    even = np.asarray(de.race_laps(bank, tid, jax.random.PRNGKey(1), de.EnvConfig(pit_share=0.0, min_laps=2)))
    short = np.asarray(de.race_laps(bank, tid, jax.random.PRNGKey(1), de.EnvConfig(pit_share=0.0, min_laps=2, length_skew=3.0)))
    assert even.min() >= 2 and short.min() >= 2 and short.max() <= even.max()
    assert short.mean() < 0.6 * even.mean()


def test_random_start_tyres_in_training_mediums_otherwise():
    from f1env import tyres as ty
    from f1env.sensors import make_bank
    from f1sim.drivers.tracks import eval_track

    bank = make_bank([eval_track("tracks", 0)])
    base = de.EnvConfig(races=8, cars=22, race=de.RaceConfig(weather=__import__("f1env").weather.WeatherParams(rain_share=0.0)))
    st, _ = de.compiled("reset", base)(bank, jax.random.PRNGKey(0))
    assert bool(jnp.all(st.race.tyres.compound == ty.MEDIUM))
    st, _ = de.compiled("reset", base._replace(start_tyres=(1.0, 1.0, 1.0)))(bank, jax.random.PRNGKey(0))
    c = np.asarray(st.race.tyres.compound)
    assert set(np.unique(c)) == {ty.SOFT, ty.MEDIUM, ty.HARD}
    np.testing.assert_array_equal(np.asarray(st.race.tyres.used), 1 << c)


def test_the_random_principal_gives_the_learners_orders(bank):
    from f1env import orders as od

    from f1sim.drivers import env as de

    cfg = de.EnvConfig(races=4, cars=6, quali_share=0.0, learners=(True, True, True, False, False, False), random_orders=True, order_every=(1.0, 2.0))
    st, obs = jax.jit(lambda k: de.reset(bank, k, cfg))(jax.random.PRNGKey(0))
    step = jax.jit(lambda st, a, k: de.step(bank, st, a, k, cfg))
    seen = set()
    for i in range(400):
        st, obs, out, info = step(st, jnp.zeros((4, 6, de.ACTIONS)), jax.random.PRNGKey(i))
        o = st.race.orders
        seen |= {("pace", int(x)) for x in np.unique(np.asarray(o.pace[:, :3]))} | {("team", int(x)) for x in np.unique(np.asarray(o.team[:, :3]))} | {("ers", int(x)) for x in np.unique(np.asarray(o.ers[:, :3]))}
        assert np.all(np.asarray(o.pace[:, 3:]) == od.NORMAL) and np.all(np.asarray(o.team[:, 3:]) == od.NO_ORDER)  # the frozen cars get none
    assert {("pace", od.PUSH), ("pace", od.SAVE), ("ers", od.ERS_SAVE)} <= seen and len({x for h, x in seen if h == "team"}) >= 2


def test_a_decision_holds_the_inputs_for_two_physics_steps(bank, started):
    cfg, st, _ = started
    cfg = cfg._replace(decide_every=2)
    assert de.EnvConfig().decide_every == 2 and de.decision_s(cfg) == pytest.approx(0.1)
    a = jnp.zeros((3, 1, de.ACTIONS)).at[..., 1].set(1.0)  # full throttle
    key = jax.random.PRNGKey(3)
    s2, _, out, info = jax.jit(partial(de.step, cfg=cfg))(bank, st, a, key)
    k0, k1 = jax.random.split(key, 2)
    one = jax.jit(partial(de.physics_step, cfg=cfg))
    s1, _, o0, i0 = one(bank, st, a, k0)
    s1, _, o1, i1 = one(bank, s1, a, k1)
    assert (np.asarray(s2.tick) == np.asarray(st.tick) + 2).all()
    np.testing.assert_allclose(np.asarray(s2.race.clock), np.asarray(s1.race.clock))
    np.testing.assert_allclose(np.asarray(out.amounts), np.asarray(o0.amounts + o1.amounts), rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(np.asarray(out.valid), np.asarray(o0.valid))
    np.testing.assert_array_equal(np.asarray(out.steps), np.asarray(o0.steps + o1.steps))
    assert float(info["valid"]) == float(i0["valid"] + i1["valid"])


def test_a_race_ending_mid_decision_restarts_after_it(bank):
    cfg = de.EnvConfig(races=2, cars=1, time_factor=0.0)  # every race cut at once (a minute in)
    st, _ = jax.jit(partial(de.reset, cfg=cfg))(bank, jax.random.PRNGKey(1))
    st = st._replace(limit=st.race.clock + 0.05)  # over after the first physics step of the decision
    st, _, out, info = jax.jit(partial(de.step, cfg=cfg))(bank, st, jnp.zeros((2, 1, de.ACTIONS)), jax.random.PRNGKey(2))
    assert float(info["races"]) == 2.0  # each counted once
    assert (np.asarray(st.tick) == 0).all()  # restarted after the decision's last physics step
    assert (np.asarray(out.end)[np.asarray(out.valid)] == de.CUT).all()
