# social-dilemma-rl

Independent multi-agent reinforcement learning in **sequential social
dilemmas** — situations where every agent acting in its own interest makes
every agent, including itself, worse off.

This repo asks two concrete questions with tabular Q-learning agents that
have no access to each other's rewards, Q-values, or policies:

1. In a repeated two-player matrix game, does cooperation emerge purely
   from independent self-interested learning, or does it depend on the
   payoff structure of the dilemma?
2. In a spatial environment where agents share a regrowing resource, does
   independent harvesting collapse the resource, and does giving each agent
   an *inequity-averse* reward (Hughes et al., 2018) rescue it?

Both environments and the overall framing follow Leibo, Zambaldi, Lanctot,
Marecki & Graepel, ["Multi-agent Reinforcement Learning in Sequential
Social Dilemmas"](https://arxiv.org/abs/1702.03037) (AAMAS 2017).

## Install

```bash
pip install -e ".[dev]"
pytest -q
```

## Environments

### `IteratedMatrixGameEnv` — Prisoner's Dilemma / Stag Hunt / Chicken

Two agents repeatedly choose to cooperate or defect. The state each agent
observes is the joint action played over the last `history_len` rounds, so
a tabular learner can condition on recent play (tit-for-tat-style
strategies) without needing function approximation over an unbounded
history. The three payoff structures differ in *why* cooperation is hard:

- **Prisoner's Dilemma** — defection is individually optimal regardless of
  what the other player does, even though mutual cooperation pays more
  than mutual defection.
- **Stag Hunt** — mutual cooperation is the best outcome for both players,
  but cooperating is *risky*: if your partner defects, you do worse than if
  you had defected too. The obstacle is coordination, not temptation.
- **Chicken** — an anti-coordination game: mutual defection is the worst
  outcome for both, but whoever cooperates while the other defects is
  exploited.

### `CommonsHarvestEnv` — spatial tragedy of the commons

N agents move on a grid and harvest apples for individual reward (+1 per
apple). An empty cell regrows an apple with probability that increases
with the number of apples within `regrowth_radius` of it — a cell with no
apple neighbours essentially never comes back. This creates a genuine
dilemma: harvesting fast is individually rational, but a fully-harvested
neighbourhood is a point of no return within the episode.

## Results

### 1. Cooperation emergence depends on the dilemma, not just on learning

Five seeds of independent Q-learning per game, 3000 episodes each:

![Matrix game cooperation](results/matrix_game_cooperation.png)

| Game | Final cooperation rate (last 200 episodes, mean ± std over 5 seeds) |
|---|---|
| Prisoner's Dilemma | 0.048 ± 0.031 |
| Stag Hunt | 0.672 ± 0.106 |
| Chicken | 0.384 ± 0.110 |

Independent learners converge toward almost total defection in the
Prisoner's Dilemma — there is no joint history that makes cooperating
individually rational, so self-interested learning finds the
non-cooperative equilibrium reliably. In Stag Hunt, where mutual
cooperation is both safe once found and the best outcome for everyone,
the same learners cooperate most of the time. Chicken lands in between:
avoiding mutual defection matters, but so does not being the one who
blinks, and the agents settle into a mixed, higher-variance pattern. The
takeaway: "independent RL agents learn to cooperate" is not a general
property of the learning rule — it is a property of the incentive
structure the learning rule is dropped into.

### 2. The commons collapses under independent harvesting below a regrowth threshold

8 agents sharing an 8×8 grid (64 cells), 150 episodes, 4 seeds per setting:

![Commons harvest regrowth sweep](results/commons_harvest_regrowth_sweep.png)

| Regrowth rate | Mean final apple count (last 20 episodes, mean ± std over 4 seeds) |
|---|---|
| 0.005 | 1.21 ± 0.64 |
| 0.01 | 6.61 ± 1.44 |
| 0.02 | 7.89 ± 1.74 |
| 0.03 | 19.85 ± 4.71 |
| 0.05 | 40.95 ± 0.79 |
| 0.08 | 49.86 ± 0.68 |

There's no single sharp collapse point — sustainable apple count rises
roughly monotonically with regrowth rate — but below about 0.02 the
8-agent population leaves the 64-cell grid almost fully stripped at the
end of nearly every episode, while at 0.05 and above roughly two-thirds of
the grid stays stocked indefinitely. Independent harvesters don't manage
the resource toward some efficient steady state; they draw it down until
regrowth happens to catch up, and how far down depends on how generous
regrowth is, not on anything the agents are doing to protect it.

### 3. Inequity-averse reward shaping did *not* rescue sustainability here — and that's worth explaining, not hiding

Hughes et al. (2018) show that giving agents a reward penalty for being
either behind other agents (envy) or ahead of them (guilt), measured on a
smoothed reward trace, lets self-interested learners sustain cooperation
in intertemporal social dilemmas where plain reward-maximisation collapses
it. I implemented the same shaping (`InequityAversion`) and expected the
same rescue effect in `CommonsHarvestEnv`. It did not appear — at every
penalty weight tested, inequity aversion made collapse *more* likely and
*faster*, not less:

![Inequity aversion comparison](results/commons_harvest_inequity_aversion.png)

| Setting | Mean final apple count (last 20 episodes, 4 seeds) |
|---|---|
| No shaping (baseline) | 4.03 |
| Inequity aversion, alpha=0.1 | 0.00 |
| Inequity aversion, alpha=1.0 | 0.00 |
| Inequity aversion, alpha=5.0 | 0.00 |

Even the weakest penalty tested (alpha=0.1) was enough to push every run
to full collapse, while the unshaped baseline still left an average of 4
apples standing. The effect was consistent across every penalty weight
tried, not just a fluke of one setting.

The most likely reason is a real difference between this environment and
the one the effect was demonstrated in: Hughes et al.'s agents observe
other agents directly (image-based observations that include everyone's
position), so an agent can act on the fact that it is ahead or behind —
for instance, by giving a crowded patch space rather than competing for
it. My agents' egocentric observation only encodes where the apples are,
not where the other agents are, so there is no visible lever to pull. The
inequity penalty still changes the *reward signal* during training, but
with nothing in the observation for the agent to condition a different
*behaviour* on, the extra pessimism just makes agents race to harvest
before a (literally invisible) rival does — accelerating exactly the
collapse it is meant to prevent. This is a concrete, falsifiable hypothesis
for why the result differs, not a shrug — and a natural next step (see
below) rather than a loose end.

## Repository layout

```
src/social_dilemma_rl/
  envs/matrix_game.py       # Prisoner's Dilemma / Stag Hunt / Chicken
  envs/commons_harvest.py   # spatial tragedy-of-the-commons gridworld
  agents/q_learning.py      # tabular epsilon-greedy independent Q-learning
  agents/inequity_aversion.py  # Hughes et al. (2018) reward shaping
  metrics.py                 # cooperation rate, Gini coefficient
  train.py                   # training loops + CLI
experiments/
  sweep_matrix_game.py        # generates results/matrix_game_cooperation.*
  sweep_commons_harvest.py    # generates results/commons_harvest_*.*
tests/                        # pytest suite for envs, agents, metrics
```

## Usage

```bash
# Single run from the CLI
python -m social_dilemma_rl.train matrix-game --game stag_hunt --episodes 3000
python -m social_dilemma_rl.train commons-harvest --n-agents 8 --height 8 --width 8 --regrowth-rate 0.01

# Full sweeps that regenerate the figures above
python experiments/sweep_matrix_game.py
python experiments/sweep_commons_harvest.py
```

## What I'd do next

- Add other agents' positions to the commons-harvest observation (even a
  coarse local count) so the inequity-aversion penalty has a behaviour to
  attach to, and re-run the comparison in (3) to see whether that alone
  reverses the effect.
- Replace tabular Q-learning with a small neural Q-network so the grid can
  scale past what a hashable 5×5 egocentric view can represent.
- Add a punishment/"zap" action, as in the original Sequential Social
  Dilemma suite, so agents can sanction free-riders directly instead of
  only being shaped by a reward term they can't act on.

## References

- Leibo, J. Z., Zambaldi, V., Lanctot, M., Marecki, J., & Graepel, T.
  (2017). Multi-agent Reinforcement Learning in Sequential Social
  Dilemmas. *AAMAS*.
- Hughes, E., Leibo, J. Z., Phillips, M., Tuyls, K., Dueñez-Guzmán, E.,
  Castañeda, A. G., Dunning, I., Zhu, T., McKee, K., Koster, R., Roff, H.,
  & Graepel, T. (2018). Inequity aversion improves cooperation in
  intertemporal social dilemmas. *NeurIPS*.

## License

MIT — see [LICENSE](LICENSE).
