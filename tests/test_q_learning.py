from social_dilemma_rl.agents.q_learning import QLearningAgent
from social_dilemma_rl.agents.inequity_aversion import InequityAversion


def test_epsilon_decays_from_start_to_end():
    agent = QLearningAgent(n_actions=2, epsilon_start=1.0, epsilon_end=0.1, epsilon_decay_steps=100, seed=0)
    assert agent.epsilon == 1.0
    for _ in range(100):
        agent.act("s")
    assert abs(agent.epsilon - 0.1) < 1e-9


def test_update_moves_q_value_toward_target():
    agent = QLearningAgent(n_actions=2, alpha=0.5, gamma=0.9, seed=0)
    agent.update(state="s", action=0, reward=1.0, next_state="s2", done=True)
    assert agent.q["s"][0] == 0.5  # 0 + 0.5 * (1.0 - 0)
    agent.update(state="s", action=0, reward=1.0, next_state="s2", done=True)
    assert agent.q["s"][0] == 0.75  # 0.5 + 0.5 * (1.0 - 0.5)


def test_greedy_act_prefers_higher_value_action():
    agent = QLearningAgent(n_actions=2, seed=0)
    agent.q["s"] = [0.0, 1.0]
    assert agent.greedy_act("s") == 1


def test_learns_simple_bandit_toward_best_arm():
    # Single state, two actions; action 1 always pays more. After enough
    # updates with exploration, the Q-value for the better arm should be
    # clearly higher.
    agent = QLearningAgent(n_actions=2, alpha=0.1, gamma=0.0, epsilon_start=0.5, epsilon_end=0.5, seed=0)
    rewards = {0: 0.0, 1: 1.0}
    for _ in range(2000):
        a = agent.act("s")
        agent.update("s", a, rewards[a], "s", done=True)
    assert agent.q["s"][1] > agent.q["s"][0]


def test_inequity_aversion_penalises_both_leader_and_laggard():
    # smoothing=1.0 makes the reward trace track the instantaneous reward
    # exactly, so the gap between agents shows up immediately: the leader
    # (agent 0) is penalised for being ahead (guilt) and the laggard
    # (agent 1) is penalised for being behind (envy).
    shaper = InequityAversion(n_agents=2, alpha=5.0, beta=5.0, smoothing=1.0)
    rewards = [1.0, 0.0]
    shaped = shaper.shape(rewards)
    assert shaped[0] < rewards[0]
    assert shaped[1] < rewards[1]
