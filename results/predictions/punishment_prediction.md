# Pre-registered prediction: does the envy penalty need punishment to work?

Committed before running any cell of the Step 3 experiment. Steps 1-2 (the
optional fine/dummy sixth action and its tests) were already built on this
branch before this file existed -- that's explicitly allowed by this
experiment's own stop-and-wait rule, which blocks the experimental run,
not the implementation, on this prediction being written first.

## Background

Result 3 found that Hughes et al. (2018)'s inequity-aversion penalty
collapsed the apple commons in this repo instead of rescuing it, and
Result 4 showed that giving agents visibility of nearby agents didn't fix
that. One candidate explanation not yet tested: in Hughes et al.'s
environment, agents can directly punish one another (a fining beam); in
this repo, until now, they could not. This experiment adds an optional
sixth action, `fine`, that lets an agent pay a small cost to make the
nearest other agent in range pay a much larger one, plus a `dummy` sixth
action (does nothing) as a control for the exploration-space change alone.

## Prediction (Zahra's own words)

At first, agents will grab the apples as they did before. Once they start
getting fined, they will become less and less greedy, for two reasons:
they learn to avoid the fine, and they find that sharing earns them more
reward over time. So I expect more apples to be left when agents can fine
each other than when they can't.

With fining on, I expect about 15 apples left at the end.

I expect fining to help only envious agents.

## Primary metric (fixed now, before any run)

Final apple count, IQM over the last 20 episodes, 10 seeds -- same metric
and window as Results 3-5, so this is directly comparable. Main comparison:
envy-only, fine vs. dummy.

## Secondary metrics (fixed now, before any run)

- Steps-to-collapse, IQM over the last 20 episodes (as in Results 3-4).
- Fines attempted and fines landed per episode (does the "fine" action
  even get used, and how often does it find a target).
- Collective return including fines (raw reward plus fine costs, summed
  across agents).
- Every other cell in the full 3x4 grid (no sixth action / dummy / fine) x
  (no penalty / envy-only / guilt-only / both), reported honestly even
  where it doesn't bear on the main comparison above.

## Design (fixed now)

Same grid, regrowth rate/radius, episode length, and agent-visible
observation setting as Results 3-5 (8 agents, 8x8 grid, 0.3 initial apple
density, regrowth_radius=1, regrowth_rate=0.01, episode_len=200, 150
episodes, agent_visibility=True), the same 10 seeds (seed = seed_index *
13 for seed_index in range(10)) used in `sweep_agent_visibility.py` and
`sweep_proxy_reward.py`. Fine costs at their defaults (punisher pays 1,
fined agent pays 50). Inequity-aversion trace computed from apple rewards
only (fine_trace_includes_fines left at its default, False) in this main
grid -- the paper's actual trace formula and other fine costs are
exploratory follow-ups (Step 4), not part of this pre-registered
comparison.
