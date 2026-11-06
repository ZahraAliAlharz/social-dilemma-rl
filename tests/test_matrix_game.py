from social_dilemma_rl.envs.matrix_game import COOPERATE, DEFECT, IteratedMatrixGameEnv


def test_reset_shape():
    env = IteratedMatrixGameEnv(game="prisoners_dilemma", history_len=2, episode_len=10)
    obs0, obs1 = env.reset()
    assert obs0 == obs1
    assert len(obs0) == 2


def test_payoffs_prisoners_dilemma():
    env = IteratedMatrixGameEnv(game="prisoners_dilemma", history_len=1, episode_len=10)
    env.reset()
    (_o0, _o1), (r0, r1), _done, info = env.step(COOPERATE, COOPERATE)
    assert (r0, r1) == (3.0, 3.0)
    assert info["mutual_cooperation"] is True

    env.reset()
    (_o0, _o1), (r0, r1), _done, info = env.step(DEFECT, COOPERATE)
    assert (r0, r1) == (5.0, 0.0)
    assert info["mutual_cooperation"] is False


def test_episode_terminates():
    env = IteratedMatrixGameEnv(episode_len=5)
    env.reset()
    done = False
    steps = 0
    while not done:
        (_o0, _o1), _r, done, _info = env.step(COOPERATE, COOPERATE)
        steps += 1
    assert steps == 5


def test_history_updates():
    env = IteratedMatrixGameEnv(history_len=1, episode_len=10)
    env.reset()
    (obs0, _obs1), _r, _done, _info = env.step(DEFECT, COOPERATE)
    assert obs0 == ((DEFECT, COOPERATE),)


def test_invalid_game_raises():
    try:
        IteratedMatrixGameEnv(game="not_a_game")
    except ValueError:
        return
    raise AssertionError("expected ValueError for unknown game")
