# Handoff: does the envy penalty need punishment to work?

Branch: `punishment-experiment` (off `master`, never merged into it by me).

## Status: blocked on Step 0 (prediction gate)

`results/predictions/punishment_prediction.md` does not exist yet. Per the
task spec, Steps 1 and 2 (build + tests) are allowed to proceed while
waiting for it, but no experimental run of any kind -- including a "quick
look" -- happens before Zahra's own prediction is written and committed.
**I have not run anything in Step 3 and will not until that file exists.**

## Done so far

### Step 1: add the optional sixth action (commit `d964b8e`)

`src/social_dilemma_rl/envs/commons_harvest.py`:
- `punishment_mode: str = "off"` (new constructor arg; values `"off"`,
  `"dummy"`, `"fine"`). Off by default -- `n_actions` stays 5, identical to
  every existing result.
- `"dummy"`: the sixth action exists (so the action-space/exploration
  change is present) but never moves the agent and never changes any
  reward. Control for the exploration-space change alone, per the task
  spec.
- `"fine"`: the sixth action never moves the agent either; instead it
  finds the *nearest* other agent within `view_radius` (same square/
  Chebyshev neighbourhood already used by `_nearby_agent_bucket` and
  `_visible_apple_count`, for consistency), and if found, costs the
  punisher `fine_cost_self` (default 1.0) and the target
  `fine_cost_target` (default 50.0). Ties for nearest are broken by the
  env's own `self.rng` (reproducible given a fixed seed). No one in range
  = free, no-op.
- `step()`'s returned `rewards` stay exactly as before (raw apple-harvest
  only, nothing fine-related mixed in). Fine outcomes are reported
  separately via `info["fines_attempted"]`, `info["fines_hit"]`,
  `info["fine_adjustments"]` (signed per-agent list) so callers decide how
  to use them -- same pattern the repo already uses to keep logged harvest
  totals clean of inequity-aversion/proxy-reward shaping.

### Step 1 (continued): wire it through training (commit `dba3b8d`)

`src/social_dilemma_rl/train.py` (`train_commons_harvest`):
- New args: `punishment_mode`, `fine_cost_self`, `fine_cost_target`,
  `fine_trace_includes_fines` (all default to off/0/no-op, so every
  existing call site and result is unaffected).
- Fine costs are applied to *training* reward only, after inequity-aversion
  shaping (if any) -- the logged raw harvest total never includes them,
  matching how the proxy-reward bonus and inequity-aversion shaping are
  already kept out of the raw numbers.
- By default (`fine_trace_includes_fines=False`), the inequity-aversion
  trace is computed from apple rewards only, matching Hughes et al.'s
  original formulation and the task spec's default. Setting it `True`
  instead feeds the fine-adjusted reward into the trace, for the
  exploratory follow-up in Step 4 -- not used in the main Step 3 grid.
- New per-episode logs: `episode_fines_attempted`, `episode_fines_hit`,
  `episode_collective_return_with_fines` (raw reward + fine adjustments,
  summed across agents, per episode).

### Step 2: tests (commit `5906c6f`, 13 new tests, 55/55 passing)

`tests/test_punishment.py` covers: punishment off by default leaves
`n_actions` at 5; invalid `punishment_mode` raises; fine hits the nearest
agent and charges both sides correctly; a miss is free; nearest-of-several
is chosen correctly; a tie between two equidistant agents is broken by the
RNG and is reproducible given the same seed; the dummy action never
changes any reward; fines never leak into the raw harvest total (checked
with non-integer fine costs so any leak would be visible); `punishment_mode
="off"` reproduces the pre-existing baseline bit-for-bit; and
`fine_trace_includes_fines` actually changes the shaped training reward
(see the bug note below for why this test exists).

Full suite: `pytest -q` -> `55 passed`.

## Something I caught and fixed while building this (not in the original plan)

My first draft of the `fine_trace_includes_fines=True` path in `train.py`
had a double-counting bug: it folded the fine into the reward fed to the
inequity-aversion shaper, then *also* added the fine adjustment again
afterward unconditionally whenever `punishment_mode == "fine"` -- so a
landed fine would have been subtracted from training reward twice in that
one combination (`use_inequity_aversion=True` **and**
`fine_trace_includes_fines=True`). Fixed before any test or commit saw it:
the fine is now added exactly once, either baked into what gets shaped
(when the flag is on) or added after shaping (the default, apples-only-trace
path). `test_fine_trace_includes_fines_flag_changes_the_shaped_training_reward`
exists specifically to keep this from regressing silently, since the two
paths otherwise look identical in isolation.

This only affects the Step 4 follow-up (`fine_trace_includes_fines=True`
is not used in the Step 3 main grid), so it didn't change anything already
reported to Zahra, but flagging it here since it's the kind of easy-to-miss
reward-arithmetic bug the earlier Result 4 writeup specifically called out
needing to check for.

## Not started yet (blocked on Step 0)

- Step 3: the 3x4 sweep (no-sixth-action / dummy / fine) x (no penalty /
  envy-only / guilt-only / both), reusing Result 4's exact env setup (8
  agents, 8x8 grid, density 0.3, regrowth_radius 1, regrowth_rate 0.01,
  200 steps, 150 episodes, `agent_visibility=True`, 10 seeds, `seed=seed*13`
  for `seed in range(10)` -- the same scheme `sweep_agent_visibility.py`
  and `sweep_proxy_reward.py` already use). No sweep script exists yet;
  I'll build `experiments/sweep_punishment.py` once the prediction is in,
  following the same structure as those two scripts.
- Step 4 follow-ups (paper's trace formula, smaller fine costs, 10 new
  seeds) -- exploratory, after Step 3 is committed.
- Step 5 write-up (README "Result 6", related-work check including arXiv
  2610.07881, `docs/explain.md`).

## Open questions for Zahra

1. **Your prediction, in your own words**, at
   `results/predictions/punishment_prediction.md` (see
   `results/predictions/proxy_reward_prediction.md` or
   `results/predictions/agent_visibility_prediction.md` for the format
   this repo's other predictions use -- background, prediction, primary/
   secondary metrics, design). I'm not going to draft this or suggest an
   answer; once it's committed I'll move on to Step 3.
2. Nothing else is blocking right now -- Steps 1-2 are done and tested.
   Once your prediction is in, I'll build the sweep script and report
   Step 3's result exactly as it comes out, including if agents rarely or
   never end up using the fine action at all.

## Reproduction (Steps 1-2, available now)

```bash
pytest -q tests/test_punishment.py   # 13 new tests
pytest -q                            # full suite, 55 passed
```

No sweep/figure/CSV commands yet -- those come with Step 3.
