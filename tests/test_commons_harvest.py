from social_dilemma_rl.envs.commons_harvest import CommonsHarvestEnv


def test_reset_returns_one_obs_per_agent():
    env = CommonsHarvestEnv(height=6, width=6, n_agents=3, view_radius=1, seed=0)
    obs = env.reset()
    assert len(obs) == 3
    for o in obs:
        assert len(o) == 3 * 3


def test_harvest_removes_apple_and_pays_reward():
    env = CommonsHarvestEnv(height=4, width=4, n_agents=1, initial_apple_density=1.0, regrowth_rate=0.0, seed=0)
    env.reset()
    assert env.apples.all()
    obs, rewards, done, info = env.step([4])  # stay
    assert rewards[0] == 1.0
    assert not env.apples[env.positions[0]]


def test_no_apples_no_regrowth_without_neighbours():
    env = CommonsHarvestEnv(height=5, width=5, n_agents=1, initial_apple_density=0.0, regrowth_rate=0.5, seed=0)
    env.reset()
    assert not env.apples.any()
    for _ in range(20):
        _obs, _rewards, _done, info = env.step([4])
    assert info["total_apples"] == 0


def test_episode_terminates():
    env = CommonsHarvestEnv(episode_len=5, n_agents=2, seed=0)
    env.reset()
    done = False
    steps = 0
    while not done:
        _obs, _r, done, _info = env.step([4, 4])
        steps += 1
    assert steps == 5


def test_agents_stay_within_bounds():
    env = CommonsHarvestEnv(height=3, width=3, n_agents=1, seed=0)
    env.reset()
    env.positions = [(0, 0)]
    env.step([0])  # move "up" from the top-left corner
    assert env.positions[0] == (0, 0)
