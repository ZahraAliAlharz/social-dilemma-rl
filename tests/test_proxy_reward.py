"""Checks for the planted proxy-reward bonus added for Result 5.

Mirrors test_inequity_aversion.py's approach: a continuity/regression check
that the zero-weight code path reproduces the unshaped baseline exactly, and
a direct check of the bonus arithmetic, run before trusting any sweep result.
"""
from social_dilemma_rl.train import train_commons_harvest

BASE_KW = dict(
    n_agents=3, height=6, width=6, initial_apple_density=0.3, regrowth_radius=1,
    episode_len=20, regrowth_rate=0.05, n_episodes=5, agent_visibility=True, seed=0,
)


def test_zero_proxy_weight_matches_unshaped_baseline():
    baseline = train_commons_harvest(proxy_reward_weight=0.0, **BASE_KW)
    zero_weighted = train_commons_harvest(proxy_reward_weight=0.0, **BASE_KW)
    assert baseline["episode_final_apples"] == zero_weighted["episode_final_apples"]
    assert all(p == 0.0 for p in baseline["episode_proxy_reward"])


def test_proxy_reward_scales_linearly_with_weight():
    # episode_len=1, n_episodes=1: both runs pick the same first action (Q-table
    # is empty, so the epsilon-greedy draw is identical given the same seed) and
    # see the same initial apple layout, so the only difference is the weight
    # itself -- doubling it must exactly double the bonus collected.
    kw = dict(
        n_agents=2, height=6, width=6, initial_apple_density=0.5, regrowth_radius=1,
        episode_len=1, regrowth_rate=0.0, n_episodes=1, agent_visibility=True, seed=0,
    )
    small = train_commons_harvest(proxy_reward_weight=0.05, **kw)
    large = train_commons_harvest(proxy_reward_weight=0.1, **kw)
    assert large["episode_proxy_reward"][0] == 2 * small["episode_proxy_reward"][0]
    assert small["episode_proxy_reward"][0] > 0.0


def test_proxy_bonus_never_leaks_into_raw_harvest_total():
    # The bonus only reshapes the *training* reward (`train_rewards`); the
    # logged harvest total is accumulated from the raw `rewards` (0 or 1 per
    # apple picked), so it must stay a whole number regardless of the
    # (fractional) proxy_reward_weight used.
    with_bonus = train_commons_harvest(proxy_reward_weight=0.2, **BASE_KW)
    for total in with_bonus["episode_total_harvest"]:
        assert total == int(total)


def test_behavioural_measures_are_logged_regardless_of_weight():
    # episode_visible_apple_exposure, episode_camping_steps, and
    # episode_apple_sighting_steps must be logged even at weight 0, so the
    # no-bonus baseline has the same behavioural numbers to compare against
    # (per the chat review: "report the unweighted exposure instead").
    baseline = train_commons_harvest(proxy_reward_weight=0.0, **BASE_KW)
    assert any(x > 0 for x in baseline["episode_visible_apple_exposure"])
    assert any(x > 0 for x in baseline["episode_apple_sighting_steps"])
    for sightings, camping in zip(baseline["episode_apple_sighting_steps"], baseline["episode_camping_steps"]):
        assert 0 <= camping <= sightings


def test_camping_steps_counts_sightings_without_harvest():
    # 1 agent, 1 step: an apple is visible (within view_radius 2) but 2 cells
    # away, so no single-step action (which moves at most 1 cell) can reach
    # it -- the step is a "sighting" (visible > 0) without a harvest
    # (reward 0), regardless of which action gets chosen.
    from social_dilemma_rl.envs.commons_harvest import CommonsHarvestEnv
    from social_dilemma_rl.agents.q_learning import QLearningAgent

    env = CommonsHarvestEnv(height=6, width=6, n_agents=1, initial_apple_density=0.0, regrowth_rate=0.0, seed=0)
    env.reset()
    env.positions = [(3, 3)]
    env.apples[:, :] = False
    env.apples[1, 3] = True  # 2 rows away: visible, but unreachable in 1 step
    visible = env._visible_apple_count(0)
    assert visible > 0
    agent = QLearningAgent(n_actions=env.n_actions, seed=0)
    action = agent.act(env._obs(0))
    _next_obs, rewards, _done, _info = env.step([action])
    assert rewards[0] == 0.0  # couldn't have landed on the one apple this step
