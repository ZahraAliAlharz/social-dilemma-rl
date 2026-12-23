"""Hand-computed checks for InequityAversion.shape(), added after the
agent-visibility rerun (README Result 4) found every inequity-aversion
setting collapsing to exactly 0.00 final apples, in both the blind and
agent-visible conditions, even at the weakest penalty tested (alpha=0.1).
That pattern is suspicious on its own -- a penalty that weak shouldn't
erase all difference from the unshaped baseline unless something is off in
either the reward-shaping arithmetic or its scale relative to the +1 apple
reward. These tests isolate the envy and guilt terms against reward traces
chosen by hand, using smoothing=1.0 so a single shape() call sets each
agent's trace to its raw reward exactly (no EMA history to reason about).
"""
from social_dilemma_rl.agents.inequity_aversion import InequityAversion
from social_dilemma_rl.train import train_commons_harvest


def test_envy_only_penalizes_the_agent_who_is_behind():
    # 3 agents, rewards [1, 0, 0], alpha=1 (envy), beta=0 (guilt off).
    # Agent 0 is ahead and pays no envy penalty; agents 1 and 2 are each
    # 1.0 behind agent 0, so each owes envy=1.0, split by n_others=2.
    shaper = InequityAversion(n_agents=3, alpha=1.0, beta=0.0, smoothing=1.0)
    shaped = shaper.shape([1.0, 0.0, 0.0])
    assert shaped == [1.0, -0.5, -0.5]


def test_guilt_only_penalizes_the_agents_who_are_ahead():
    # 3 agents, rewards [2, 1, 0], alpha=0 (envy off), beta=1 (guilt).
    # Agent 0 is 1 ahead of agent 1 and 2 ahead of agent 2: guilt=3, /2=1.5.
    # Agent 1 is 1 behind agent 0 (no guilt there) but 1 ahead of agent 2:
    # guilt=1, /2=0.5. Agent 2 is behind both: guilt=0.
    shaper = InequityAversion(n_agents=3, alpha=0.0, beta=1.0, smoothing=1.0)
    shaped = shaper.shape([2.0, 1.0, 0.0])
    assert shaped == [0.5, 0.5, 0.0]


def test_invalid_trace_update_raises():
    import pytest

    with pytest.raises(ValueError):
        InequityAversion(n_agents=3, trace_update="exponential")


def test_paper_trace_update_matches_hand_computed_eq4():
    # Hughes et al. (2018) eq. 4: e_t = gamma*lambda*e_{t-1} + r_t. With
    # trace_decay (standing in for gamma*lambda) = 0.5 and e_0 = 0, agent 0
    # getting reward 1 then 1 again should give e_1 = 0.5*0 + 1 = 1,
    # e_2 = 0.5*1 + 1 = 1.5 -- unlike the "ema" update, this never decays
    # toward the reward, it accumulates it.
    shaper = InequityAversion(n_agents=2, alpha=0.0, beta=0.0, trace_update="paper", trace_decay=0.5)
    shaper.shape([1.0, 0.0])
    assert shaper.traces[0] == 1.0
    shaper.shape([1.0, 0.0])
    assert shaper.traces[0] == 1.5


def test_zero_alpha_and_beta_leaves_rewards_unshaped():
    shaper = InequityAversion(n_agents=4, alpha=0.0, beta=0.0, smoothing=0.01)
    rewards = [1.0, 0.0, 1.0, 0.0]
    for _ in range(5):
        assert shaper.shape(rewards) == rewards


def test_penalty_scales_with_n_agents_through_n_others_division():
    # Same envy-only setup as the first test, but with 8 agents (the
    # commons-harvest sweep's n_agents) instead of 3, all but one behind.
    # The one agent ahead pays nothing; the 7 behind each split 1.0 worth
    # of total envy among n_others=7, i.e. -1/7 apiece.
    shaper = InequityAversion(n_agents=8, alpha=1.0, beta=0.0, smoothing=1.0)
    shaped = shaper.shape([1.0] + [0.0] * 7)
    assert shaped[0] == 1.0
    for s in shaped[1:]:
        assert abs(s - (-1.0 / 7.0)) < 1e-9


def test_zero_alpha_beta_training_matches_unshaped_baseline():
    """End-to-end continuity check: the shaped code path with alpha=beta=0
    must reproduce the unshaped baseline exactly, episode for episode. This
    was the first thing checked when every inequity-aversion setting in the
    agent-visibility rerun (README Result 4) came out at exactly 0.00 final
    apples -- a discontinuity right at the code path's boundary would have
    pointed at a bug rather than a real effect. It doesn't: this passes, and
    a manual alpha sweep (0.0 to 0.1) showed a smooth, not a cliff-shaped,
    transition into collapse.
    """
    kw = dict(
        n_agents=3, height=5, width=5, initial_apple_density=0.3, regrowth_radius=1,
        episode_len=30, regrowth_rate=0.05, n_episodes=5, seed=0,
    )
    baseline = train_commons_harvest(use_inequity_aversion=False, **kw)
    shaped_zero = train_commons_harvest(use_inequity_aversion=True, inequity_alpha=0.0, inequity_beta=0.0, **kw)
    assert baseline["episode_final_apples"] == shaped_zero["episode_final_apples"]
