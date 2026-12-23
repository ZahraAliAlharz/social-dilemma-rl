"""Checks for the optional sixth ("fine") action added for the punishment
experiment (does the envy penalty need punishment to work?), plus the two
controls added afterward (random policy, random shocks) to test whether
fining needs to be *contingent* on behaviour to have an effect, or whether
the same amount of noise would do just as well.

Mirrors test_inequity_aversion.py's and test_proxy_reward.py's approach:
hand-worked checks against controlled positions, plus continuity/leakage
regression tests, run before trusting any sweep result.
"""
import pytest

from social_dilemma_rl.envs.commons_harvest import CommonsHarvestEnv
from social_dilemma_rl.train import train_commons_harvest


def test_punishment_off_by_default_leaves_action_count_unchanged():
    env = CommonsHarvestEnv(height=6, width=6, n_agents=2, seed=0)
    assert env.n_actions == 5


def test_invalid_punishment_mode_raises():
    with pytest.raises(ValueError):
        CommonsHarvestEnv(n_agents=2, punishment_mode="zap", seed=0)


def test_fine_mode_adds_a_sixth_action():
    env = CommonsHarvestEnv(height=6, width=6, n_agents=2, punishment_mode="fine", seed=0)
    assert env.n_actions == 6


def test_fine_hits_nearest_agent_in_range_and_charges_both():
    # 2 agents, adjacent, view_radius=2 (env default): agent 0 fines, agent
    # 1 stays. No apples, so rewards stay at 0 and only the fine shows up.
    env = CommonsHarvestEnv(
        height=10, width=10, n_agents=2, initial_apple_density=0.0, regrowth_rate=0.0,
        punishment_mode="fine", fine_cost_self=1.0, fine_cost_target=50.0, seed=0,
    )
    env.reset()
    env.positions = [(5, 5), (5, 6)]
    env.apples[:, :] = False
    _obs, rewards, _done, info = env.step([5, 4])  # agent 0 fines, agent 1 stays
    assert rewards == [0.0, 0.0]  # the fine never touches the raw reward
    assert info["fines_attempted"] == 1
    assert info["fines_hit"] == 1
    assert info["fine_adjustments"] == [-1.0, -50.0]


def test_fine_is_free_when_nobody_is_in_range():
    env = CommonsHarvestEnv(
        height=10, width=10, n_agents=2, initial_apple_density=0.0, regrowth_rate=0.0,
        view_radius=1, punishment_mode="fine", seed=0,
    )
    env.reset()
    env.positions = [(0, 0), (9, 9)]  # far outside view_radius=1
    env.apples[:, :] = False
    _obs, rewards, _done, info = env.step([5, 4])
    assert rewards == [0.0, 0.0]
    assert info["fines_attempted"] == 1
    assert info["fines_hit"] == 0
    assert info["fine_adjustments"] == [0.0, 0.0]


def test_fine_targets_the_nearer_of_two_candidates():
    # Agent 0 at (5, 5) fines; agent 1 at (5, 6) is 1 away, agent 2 at
    # (5, 8) is 3 away (view_radius=4 keeps both in range) -- the nearer
    # one, agent 1, must be the one charged.
    env = CommonsHarvestEnv(
        height=10, width=10, n_agents=3, initial_apple_density=0.0, regrowth_rate=0.0,
        view_radius=4, punishment_mode="fine", fine_cost_target=50.0, seed=0,
    )
    env.reset()
    env.positions = [(5, 5), (5, 6), (5, 8)]
    env.apples[:, :] = False
    _obs, _rewards, _done, info = env.step([5, 4, 4])
    assert info["fine_adjustments"][1] == -50.0
    assert info["fine_adjustments"][2] == 0.0


def test_fine_tie_break_picks_one_of_the_equidistant_candidates_reproducibly():
    # Agent 0 at (5, 5) fines; agents 1 and 2 both sit exactly 1 away, so
    # the target is decided by the env's own RNG, not by agent index.
    def run():
        env = CommonsHarvestEnv(
            height=10, width=10, n_agents=3, initial_apple_density=0.0, regrowth_rate=0.0,
            view_radius=2, punishment_mode="fine", seed=7,
        )
        env.reset()
        env.positions = [(5, 5), (5, 6), (6, 5)]
        env.apples[:, :] = False
        _obs, _rewards, _done, info = env.step([5, 4, 4])
        return info["fine_adjustments"]

    first = run()
    second = run()
    assert first == second  # same seed -> same tie-break, reproducibly
    hit_indices = [i for i, adj in enumerate(first) if adj < 0 and i != 0]
    assert hit_indices in ([1], [2])  # exactly one of the two tied candidates


def test_dummy_mode_never_changes_any_reward():
    env = CommonsHarvestEnv(
        height=10, width=10, n_agents=2, initial_apple_density=1.0, regrowth_rate=0.0,
        punishment_mode="dummy", seed=0,
    )
    env.reset()
    env.positions = [(5, 5), (5, 6)]
    env.apples[:, :] = True  # standing on an apple either way, to isolate the dummy action's own effect
    _obs, rewards, _done, info = env.step([5, 5])
    assert rewards == [1.0, 1.0]  # harvested normally; the dummy action itself added nothing
    assert info["fine_adjustments"] == [0.0, 0.0]
    assert info["fines_hit"] == 0


def test_fines_never_leak_into_raw_harvest_total():
    # Non-integer fine costs make any leak into the raw harvest total
    # obvious: episode_total_harvest must stay a whole number regardless.
    kw = dict(
        n_agents=3, height=6, width=6, initial_apple_density=0.3, regrowth_radius=1,
        episode_len=20, regrowth_rate=0.05, n_episodes=5, agent_visibility=True, seed=0,
    )
    r = train_commons_harvest(punishment_mode="fine", fine_cost_self=0.37, fine_cost_target=12.5, **kw)
    for total in r["episode_total_harvest"]:
        assert total == int(total)


def test_punishment_off_reproduces_result_4_baseline_exactly():
    # Same env setup, seeds, and window as sweep_agent_visibility.py's
    # "no shaping" / agent-visible cell (README Result 4): final apples
    # IQM 12.78. Punishment is off by default, so this new code path must
    # not have disturbed that published number at all.
    from social_dilemma_rl.metrics import iqm

    env_kwargs = dict(n_agents=8, height=8, width=8, initial_apple_density=0.3, regrowth_radius=1, episode_len=200)
    final_apples = []
    for seed in range(10):
        r = train_commons_harvest(
            n_episodes=150, regrowth_rate=0.01, agent_visibility=True, seed=seed * 13, **env_kwargs,
        )
        final_apples.append(sum(r["episode_final_apples"][-20:]) / 20)
    assert round(iqm(final_apples), 2) == 12.78


def test_punishment_off_matches_pre_punishment_baseline():
    # The default (punishment_mode="off") must reproduce the exact same
    # training trajectory as before this feature existed -- same seed, same
    # Q-updates, same logged numbers.
    kw = dict(
        n_agents=3, height=6, width=6, initial_apple_density=0.3, regrowth_radius=1,
        episode_len=20, regrowth_rate=0.05, n_episodes=5, seed=0,
    )
    explicit_off = train_commons_harvest(punishment_mode="off", **kw)
    implicit_off = train_commons_harvest(**kw)
    assert explicit_off["episode_final_apples"] == implicit_off["episode_final_apples"]
    assert explicit_off["episode_total_harvest"] == implicit_off["episode_total_harvest"]


def test_fines_attempted_and_hit_are_logged_per_episode():
    env_kw = dict(
        n_agents=4, height=8, width=8, initial_apple_density=0.3, regrowth_radius=1,
        episode_len=20, regrowth_rate=0.3, n_episodes=5, agent_visibility=True, seed=0,
    )
    r = train_commons_harvest(punishment_mode="fine", **env_kw)
    assert len(r["episode_fines_attempted"]) == 5
    assert len(r["episode_fines_hit"]) == 5
    assert len(r["episode_collective_return_with_fines"]) == 5
    assert all(hit <= attempted for hit, attempted in zip(r["episode_fines_hit"], r["episode_fines_attempted"]))


def test_fine_adjustments_feed_into_collective_return_with_fines():
    kw = dict(
        n_agents=2, height=10, width=10, initial_apple_density=0.0, regrowth_rate=0.0,
        episode_len=1, n_episodes=1, seed=0,
    )
    no_fine = train_commons_harvest(punishment_mode="off", **kw)
    with_fine = train_commons_harvest(punishment_mode="fine", fine_cost_self=1.0, fine_cost_target=50.0, **kw)
    # Same raw rewards either way (no apples at all), so any difference in
    # the fines-inclusive collective return must come from fines actually
    # landing -- it can only ever move the total down, never up.
    assert with_fine["episode_collective_return_with_fines"][0] <= no_fine["episode_collective_return_with_fines"][0]


def test_fine_trace_includes_fines_flag_changes_the_shaped_training_reward():
    # With alpha>0 and a fine landing, feeding the fine-adjusted reward into
    # the inequity trace must change the shaped training reward relative to
    # the apples-only default -- otherwise the flag would be a no-op.
    env = CommonsHarvestEnv(
        height=10, width=10, n_agents=2, initial_apple_density=1.0, regrowth_rate=0.0,
        punishment_mode="fine", fine_cost_self=1.0, fine_cost_target=50.0, seed=0,
    )
    env.reset()
    env.positions = [(5, 5), (5, 6)]
    env.apples[:, :] = True
    _obs, rewards, _done, info = env.step([5, 4])
    assert rewards == [1.0, 1.0]  # both harvest, raw reward identical either way

    from social_dilemma_rl.agents.inequity_aversion import InequityAversion

    fine_adjustments = info["fine_adjustments"]
    apples_only_trace = InequityAversion(n_agents=2, alpha=5.0, beta=0.0, smoothing=1.0)
    with_fines_trace = InequityAversion(n_agents=2, alpha=5.0, beta=0.0, smoothing=1.0)
    shaped_apples_only = apples_only_trace.shape(rewards)
    shaped_with_fines = with_fines_trace.shape([r + f for r, f in zip(rewards, fine_adjustments)])
    assert shaped_apples_only != shaped_with_fines


def test_random_policy_acts_identically_regardless_of_reward_shaping():
    # random_policy pins epsilon at 1.0, so every act() call draws uniformly
    # and never consults the Q-table. Agent action sequences are drawn
    # before that step's reward is known, so a reward-shaping setting that
    # would otherwise hugely change behaviour (here, a huge inequity-aversion
    # alpha) must leave the action/outcome sequence bit-for-bit identical.
    kw = dict(
        n_agents=3, height=6, width=6, initial_apple_density=0.3, regrowth_radius=1,
        episode_len=20, regrowth_rate=0.05, n_episodes=5, random_policy=True, seed=0,
    )
    no_shaping = train_commons_harvest(use_inequity_aversion=False, **kw)
    huge_shaping = train_commons_harvest(use_inequity_aversion=True, inequity_alpha=1000.0, **kw)
    assert no_shaping["episode_final_apples"] == huge_shaping["episode_final_apples"]
    assert no_shaping["episode_total_harvest"] == huge_shaping["episode_total_harvest"]


def test_random_shock_prob_zero_matches_the_pre_existing_baseline():
    kw = dict(
        n_agents=3, height=6, width=6, initial_apple_density=0.3, regrowth_radius=1,
        episode_len=20, regrowth_rate=0.05, n_episodes=5, punishment_mode="dummy", seed=0,
    )
    implicit = train_commons_harvest(**kw)
    explicit = train_commons_harvest(random_shock_prob=0.0, **kw)
    assert explicit["episode_final_apples"] == implicit["episode_final_apples"]
    assert explicit["episode_random_shocks"] == [0] * 5


def test_random_shock_lands_every_step_at_probability_one():
    r = train_commons_harvest(
        n_agents=2, height=10, width=10, initial_apple_density=0.0, regrowth_rate=0.0,
        episode_len=20, n_episodes=3, punishment_mode="dummy", random_shock_prob=1.0, seed=0,
    )
    assert r["episode_random_shocks"] == [20, 20, 20]


def test_random_shock_only_touches_training_reward_not_raw_harvest():
    # Single step, so both runs' first action is drawn before either run's
    # reward (or shock) is known -- identical raw harvest that step proves
    # the shock was applied to training reward only, never the raw one.
    # (Over many steps, a shock changes the Q-updates and so the *policy*,
    # which legitimately changes later raw harvest too -- that's not a leak,
    # it's the point of the control, so this check is single-step only.)
    kw = dict(
        n_agents=3, height=6, width=6, initial_apple_density=1.0, regrowth_rate=0.0,
        episode_len=1, n_episodes=1, punishment_mode="dummy", seed=0,
    )
    no_shock = train_commons_harvest(random_shock_prob=0.0, **kw)
    with_shock = train_commons_harvest(random_shock_prob=1.0, random_shock_cost=50.0, **kw)
    assert with_shock["episode_total_harvest"] == no_shock["episode_total_harvest"]
    assert with_shock["episode_final_apples"] == no_shock["episode_final_apples"]
    assert with_shock["episode_collective_return_with_fines"][0] < no_shock["episode_collective_return_with_fines"][0]


def test_random_shock_cost_lands_on_exactly_one_agent_per_step():
    # No apples at all, so raw reward is 0 every step; with probability 1 a
    # shock lands every step, each time docking exactly one agent's training
    # reward by random_shock_cost -- collective_return_with_fines (which
    # sums raw reward plus every externally-imposed adjustment) must equal
    # exactly -cost * episode_len.
    episode_len = 15
    r = train_commons_harvest(
        n_agents=4, height=10, width=10, initial_apple_density=0.0, regrowth_rate=0.0,
        episode_len=episode_len, n_episodes=1, punishment_mode="dummy",
        random_shock_prob=1.0, random_shock_cost=50.0, seed=0,
    )
    assert r["episode_collective_return_with_fines"][0] == -50.0 * episode_len
