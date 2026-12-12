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


def test_agent_visibility_off_by_default_leaves_obs_unchanged():
    env = CommonsHarvestEnv(height=6, width=6, n_agents=3, view_radius=1, seed=0)
    obs = env.reset()
    assert len(obs[0]) == 3 * 3


def test_agent_visibility_appends_coarse_bucket_to_obs():
    env = CommonsHarvestEnv(height=6, width=6, n_agents=3, view_radius=1, agent_visibility=True, seed=0)
    obs = env.reset()
    for o in obs:
        assert len(o) == 3 * 3 + 1
        assert o[-1] in (0, 1, 2)


def test_agent_visibility_bucket_counts_only_nearby_agents():
    env = CommonsHarvestEnv(height=10, width=10, n_agents=4, view_radius=1, agent_visibility=True, seed=0)
    env.reset()
    env.positions = [(5, 5), (5, 6), (0, 0), (9, 9)]
    assert env._nearby_agent_bucket(0) == 1  # only (5, 6) is within radius 1
    assert env._nearby_agent_bucket(2) == 0  # (0, 0) has no one else nearby


def test_agent_visibility_bucket_saturates_at_two():
    env = CommonsHarvestEnv(height=10, width=10, n_agents=4, view_radius=2, agent_visibility=True, seed=0)
    env.reset()
    env.positions = [(5, 5), (5, 6), (5, 4), (6, 5)]
    assert env._nearby_agent_bucket(0) == 2  # 3 other agents all within radius 2, bucket saturates at "2+"


def test_visible_apple_count_counts_only_within_view_radius():
    env = CommonsHarvestEnv(height=6, width=6, n_agents=1, view_radius=1, initial_apple_density=0.0, seed=0)
    env.reset()
    env.positions = [(3, 3)]
    env.apples[:, :] = False
    env.apples[3, 3] = True  # at the agent
    env.apples[2, 3] = True  # within radius 1
    env.apples[0, 0] = True  # far outside radius 1
    assert env._visible_apple_count(0) == 2


def test_visible_apple_count_clips_at_grid_edge():
    env = CommonsHarvestEnv(height=4, width=4, n_agents=1, view_radius=2, initial_apple_density=0.0, seed=0)
    env.reset()
    env.positions = [(0, 0)]
    env.apples[:, :] = True  # every in-bounds cell has an apple
    # From the corner, radius 2 only reaches rows/cols 0-2 in-bounds (row/col
    # 3 is 3 away, outside the radius), so 3x3 = 9, not the full 4x4 grid.
    assert env._visible_apple_count(0) == 3 * 3
