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

### 4. Agent visibility fixes the baseline, not the inequity-aversion rescue — the prediction above was wrong

The hypothesis in (3) made a specific, pre-registered prediction (see
[`results/predictions/agent_visibility_prediction.md`](results/predictions/agent_visibility_prediction.md),
committed before this experiment was built or run): giving each agent a
coarse observation of how many other agents are nearby (bucketed 0 / 1 /
2+, added to the egocentric apple patch) would narrow or reverse the gap
between the unshaped baseline and inequity aversion, because agents would
finally have something in the observation to condition on. Same grid,
same regrowth rate, same four reward settings as (3), 10 seeds each
(not 4), IQM with bootstrap 95% CIs:

![Agent visibility sweep](results/agent_visibility_sweep.png)

| Setting | Final apples IQM, blind (3) | Final apples IQM, agent-visible |
|---|---|---|
| No shaping (baseline) | 3.20 [2.05, 4.63] | **12.78 [11.34, 13.89]** |
| Inequity aversion, alpha=0.1 | 0.00 | 0.00 [0.00, 0.00] |
| Inequity aversion, alpha=1.0 | 0.00 | 0.00 [0.00, 0.11] |
| Inequity aversion, alpha=5.0 | 0.00 | 0.00 [0.00, 0.35] |

The prediction failed. Visibility did not close the gap between baseline
and inequity aversion — it **widened** it. Every inequity-aversion setting
still collapses the grid almost completely (IQM at or within noise of
zero, same as before), while the *unshaped baseline* jumps roughly 4x,
from 3.20 to 12.78 final apples, once agents can see how many neighbours
are nearby. Steps-to-collapse (the secondary, also pre-registered metric)
tells the same story: the blind baseline already survived to a mean of
106 of 200 steps before going fully bare; the visible baseline survives
to 171 of 200 — agents are evidently using the new signal to avoid
crowding into the same patch. The shaped settings move only slightly
(30–37 steps blind to 42–48 visible) — later, but still a near-total wipe.

So the original hypothesis was half right and half wrong. Agents *do* use
the new observation — the large baseline improvement proves the signal is
behaviourally useful, not inert. But the inequity-aversion penalty isn't
failing merely for lack of something to act on: giving it that lever
didn't rescue it. A hypothesis consistent with this, not yet tested, is
that the shaped reward destabilizes early exploration regardless of
observability — envy/guilt penalties computed from a reward trace that
hasn't converged yet could push agents toward over-harvesting before
they've learned anything useful to condition on the visibility signal
with.

**Before trusting that, I checked whether it was a bug.** Every
inequity-aversion setting landing at *exactly* 0.00, in both the blind and
visible conditions, at every alpha tested including the weakest (0.1), is
the kind of pattern a reward-scale or implementation bug produces just as
easily as a real effect — so this got three checks before being reported
as a finding:

1. **Continuity.** Running the shaped code path with alpha=beta=0 against
   the unshaped baseline, same seed, reproduces it exactly, episode for
   episode (now a regression test,
   `test_zero_alpha_beta_training_matches_unshaped_baseline`). A manual
   sweep from alpha=0 to 0.1 showed a smooth transition — final-apples IQM
   stays in the 2-3 range (same ballpark as the unshaped baseline) through
   alpha=0.005, then drops to ~0 by alpha=0.02 and stays there. That's a
   steep slope, not a discontinuous jump at the shaped/unshaped boundary,
   which rules out a code-path bug as the explanation.
2. **Unit tests against hand-computed examples.** `InequityAversion.shape()`
   now has 4 tests (`tests/test_inequity_aversion.py`) checking the envy
   term, the guilt term, the alpha=beta=0 identity, and the 1/n_others
   division, each against a worked-by-hand expected output. All pass —
   the arithmetic is doing what Hughes et al.'s formula says.
3. **Reward scale.** At alpha=0.1 (the weakest setting tested), the actual
   per-agent-step penalty measured during training averages ≈0.001 and
   peaks ≈0.005 — tiny next to the +1 reward for an apple. The penalty is
   *not* overwhelming the raw reward signal at any single step. What
   apparently matters is that it's a small, systematic, persistent bias
   rather than a large one-off: TD backups (gamma=0.95) propagate it
   through the whole trajectory, and on top of an equilibrium that's
   already fragile at this regrowth rate (Result 2 puts 0.01 well inside
   the collapse-prone regime even with no shaping at all), that's
   apparently enough to tip it.

None of this proves the "destabilizes early exploration" explanation —
that would need the delayed-penalty experiment in "What I'd do next" — but
it rules out the obvious alternative (a bug), so the result stands as
reported above rather than as an artifact.

Max Q-table size stayed in the low thousands per setting (2,330–5,635)
against a nominal patch space of ~3.4×10⁷ (visible: ~1.0×10⁸, the 3-way
bucket's factor) — the grid is small enough that only a tiny fraction of
the nominal space is ever reached, and training converged normally with
the larger observation in every setting tested.

### 5. A planted proxy-reward bonus — the predicted exploit didn't happen

[`results/predictions/proxy_reward_prediction.md`](results/predictions/proxy_reward_prediction.md)
(committed before this experiment was built or run) planted a deliberate
reward flaw: on top of the true per-step reward (+1 for harvesting an
apple), agents' *training* reward also gets a bonus proportional to the
number of apples currently visible in their local view — a proxy meant to
encourage sustainability by rewarding agents for keeping apples standing
nearby. The predicted failure mode: an agent can collect that bonus by
camping next to a dense, undepleted patch without harvesting any more
sustainably, so the proxy and the true objective (final apple count) would
decouple — proxy reward rising with bonus weight, true objective not
following it by a comparable margin. Same grid, same agent-visible
observation setting as Result 4's baseline, no inequity-aversion shaping,
10 seeds per weight, IQM with bootstrap 95% CIs:

![Proxy reward sweep](results/proxy_reward_sweep.png)

| Bonus weight | Final apples IQM (true objective) | Total harvest IQM (true reward) | Visible-apple exposure IQM (unweighted) | Camping rate IQM (saw an apple, didn't take it) |
|---|---|---|---|---|
| No bonus (baseline) | 12.78 [11.34, 13.89] | 82.16 [76.49, 86.47] | 2782.5 [2575.2, 2948.7] | 0.893 [0.890, 0.895] |
| Small (0.01) | 10.28 [8.82, 12.04] | 90.38 [86.45, 93.81] | 4172.4 [3931.7, 4347.4] | 0.906 [0.905, 0.909] |
| Medium (0.05) | 13.11 [10.79, 14.70] | 91.48 [85.50, 98.42] | 4339.9 [3959.2, 4698.9] | 0.910 [0.908, 0.912] |
| Large (0.2) | 14.53 [12.84, 16.21] | 98.41 [93.59, 103.20] | 4806.9 [4481.6, 5112.4] | 0.913 [0.911, 0.915] |

**First pass got this wrong, and a second opinion caught it.** The first
write-up of this result reported "proxy reward collected scales 20x with
weight, true objective doesn't follow — exploitation." That's a mistake:
proxy reward *is* `weight x visible-apple exposure` by construction, so of
course it scales with weight — that's the formula, not a finding. Asked to
check this before it went into an SOP, the reviewing chat caught exactly
that (and that the pre-registered exploitation definition conflated final
apple count, the sustainability metric, with total harvest, the production
metric) and asked for the unweighted exposure, the harvest totals, and a
direct behavioural measure before drawing any conclusion. The two right-hand
columns above are that measure, logged independent of bonus weight so the
no-bonus baseline has real numbers to compare against
(`episode_visible_apple_exposure`, `episode_camping_steps` /
`episode_apple_sighting_steps` in `train.py`).

Reading it properly: exposure jumps from 2782.5 to 4172.4 (+50%, CIs not
overlapping) the moment *any* bonus is added at all, then rises only another
~15% across the remaining 20x weight increase (4172 to 4807) — almost all of
the behavioural change happens at the smallest weight tested, not scaling
with it. The camping rate moves the same way: a small, real increase from
0.893 to ~0.906 once any bonus exists (CIs don't overlap), then flattens out
(0.906 to 0.913 across the rest of the range, CIs mostly overlapping) — and
it was already ~0.89 with *no* bonus at all, because with a view radius of 2
most visible apples are too far to reach in a single step regardless of
strategy. More importantly, this mild behavioural shift did **not** trade
off against the true objective the way the prediction expected: total
harvest *rose* alongside exposure and camping rate (82.16 to 98.41) instead
of falling, and final apple count showed no reliable movement in either
direction (confidence intervals overlapping at every weight). The predicted
failure mode — agents substituting camping for harvesting, so proxy and true
reward pull apart — is not what happened; introducing the bonus nudges
agents to linger near apple-rich cells somewhat more, and that nudge
coincided with mildly more harvesting, not less, probably because "move
toward visible apples" is also a reasonable harvesting policy on its own.

Sanity checks before trusting this: bonus weight 0 reproduces the unshaped
baseline exactly (`test_zero_proxy_weight_matches_unshaped_baseline`), the
bonus arithmetic scales linearly with weight as expected
(`test_proxy_reward_scales_linearly_with_weight`), the bonus never leaks
into the logged raw harvest total, which stays a whole number of apples at
every weight (`test_proxy_bonus_never_leaks_into_raw_harvest_total`), and
the camping-rate instrumentation is checked against a hand-constructed
scenario where harvesting the one visible apple is provably impossible in a
single step (`test_camping_steps_counts_sightings_without_harvest`). The "no
bonus" row above also reproduces Result 4's agent-visible baseline number
(12.78) exactly, confirming no regression was introduced.

Two caveats on the measurements above, raised in review and worth stating
plainly rather than leaving implicit: the camping-rate metric is weak — it
sits around 0.89 even with *no* bonus at all, purely because a view radius
of 2 puts most visible apples out of reach in a single step, so it barely
distinguishes strategies and a tighter definition (e.g. steps spent directly
beside an apple without harvesting it) would do better next time. And this
result is scoped to one environment, one proxy design, and tabular agents
at the four weights tested — it doesn't generalize beyond that.

**One sentence for an SOP:** I planted a proxy reward for keeping apples in
view and pre-registered that agents would game it. They didn't: harvest
rose, and the proxy stayed aligned with the true objective at every weight
I tested.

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
  sweep_agent_visibility.py   # generates results/agent_visibility_sweep.*
  sweep_proxy_reward.py       # generates results/proxy_reward_sweep.*
results/predictions/           # pre-registered predictions, committed before the run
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
python experiments/sweep_agent_visibility.py
python experiments/sweep_proxy_reward.py
```

## What I'd do next

- Test whether the inequity-aversion penalty is destabilizing early
  exploration itself, independent of observability: run alpha=0.1 with
  agent visibility but delay the penalty until the reward trace has had
  time to settle, and see whether that (rather than visibility alone)
  is what's needed to avoid full collapse.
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
