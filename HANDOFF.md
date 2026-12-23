# Handoff: does the envy penalty need punishment to work?

Branch: `punishment-experiment` (off `master`). Merged into `master` with a
normal merge commit, on Zahra's instruction -- the branch itself is kept,
not deleted.

## Status: merged into master. Zahra's full review is still open.

Everything below was done on `punishment-experiment` and is now in
`master` too: the original task spec (Steps 0-5), plus two controls Zahra
asked for afterward (random policy, random shock matched to the real fine
rate), plus the wording fixes from her last review pass. The merge is not
the same as her reviewing the content -- that's still open. See Open
questions below.

## What's done, step by step

### Step 0: prediction gate

`results/predictions/punishment_prediction.md` -- Zahra's own prediction:
the reasoning and numbers (more apples left with fining on, ~15; fining
helps only envious agents) are hers. The wording was edited for clarity
with my help before committing. Committed at `d6d170d` before any Step 3
run.

### Step 1: the optional sixth action

- `d964b8e` -- `CommonsHarvestEnv` gets `punishment_mode` ("off" / "dummy"
  / "fine"), off by default. "fine" costs the punisher `fine_cost_self`
  (default 1) and the target `fine_cost_target` (default 50) -- these
  defaults turned out to exactly match Hughes et al.'s own stated values,
  confirmed by reading the full paper (see Step 4 notes below). Ties for
  nearest target broken by the env's own RNG.
- `dba3b8d` -- wired through `train_commons_harvest`: fine costs apply to
  training reward only, never the logged raw harvest. New per-episode
  logs: `episode_fines_attempted`, `episode_fines_hit`,
  `episode_collective_return_with_fines`.
- `6420893` -- added an optional second trace-update formula
  (`trace_update="paper"`) matching Hughes et al.'s eq. 4, for the Step 4
  follow-up. Default (`"ema"`) is unchanged from before this branch.

### Step 2: tests

`5906c6f`, `c9ad9d9`, plus the trace-formula tests folded into `6420893`.
58 tests total (42 pre-existing + 16 new), all passing. Includes the
required exact-match regression test: punishment off reproduces Result
4's published final-apples IQM of 12.78 to the penny, at full scale (10
seeds, 8 agents, 8x8 grid, `agent_visibility=True`).

```bash
pytest -q                      # 57 fast tests
pytest -q -k result_4          # the one slow regression test (~3 min)
```

### Step 3: the main experiment

`86f2789` (script) then `1de375e` (run + results). 3x4 grid (no sixth
action / dummy / fine) x (no penalty / envy-only / guilt-only / both), 10
seeds each, same env setup as Results 3-5. Main comparison (envy-only,
fine vs. dummy): final apples IQM 0.00 [0.00, 0.20] to 2.52 [1.82, 2.87]
-- direction matches Zahra's prediction, magnitude is far below the ~15
predicted. Two findings the design didn't anticipate: the dummy control
isn't neutral (no-penalty baseline moves 12.78 to 16.37 just from the
larger action space), and agents fine very often (170-230 attempts/
episode) even in the unshaped baseline where fining can only cost them
reward, making collective-return-with-fines strongly negative (~-4,400 to
-4,850) wherever fining is on. Full numbers:
[`results/punishment_sweep.csv`](results/punishment_sweep.csv),
[`results/punishment_sweep.png`](results/punishment_sweep.png).

```bash
python experiments/sweep_punishment.py   # ~35 min, 120 runs
```

### Step 4: follow-ups (exploratory, not confirmatory)

`19afc7a` (script) then `ba63e45` (run + results). All three support the
main-grid finding:
- Paper's trace formula (decay=0.9, **not** a value stated in the paper --
  confirmed by reading all 15 pages, main text and supplementary; no
  numeric gamma/lambda given anywhere): dummy 0.49, fine 2.59.
- Smaller fine costs show a dose-response, not a threshold: target cost 1
  -> 0.00, cost 5 -> 0.40, cost 50 (default) -> 2.52.
- 10 new seeds: dummy 0.00, fine 2.53 -- matches the main grid closely.

```bash
python experiments/sweep_punishment_followups.py   # ~18 min, 60 runs
```

### Step 5: write-up

`477354f`. README "Result 6" section added (regardless-of-outcome, as
instructed), stating the prediction's partial match, both unanticipated
findings, the follow-ups, and limitations (one environment, one grid size,
tabular agents, Hughes et al.'s specific fine costs) plainly. Related work
checked and cited: Mohamed, Kotamreddy & Jose (arXiv:2610.07881) study the
same collapse-under-partial-observability failure mode but attribute it to
a value-look-ahead term this repo's `InequityAversion` doesn't have --
noted as a related but not directly-transferable explanation, not claimed
as support. No novelty claimed. `docs/explain.md` added: plain-language
walkthrough of the new code, plus 10 likely professor questions left
blank for Zahra. Checked with a repo-wide grep before committing that
nothing sensitive or out of scope had leaked into the repo. The section
states plainly that the implementation was done with Claude Code, that
Zahra wrote the prediction herself, and that the work is pending her
review -- not that she has reviewed it, since she hasn't yet.

### Post-hoc controls: random policy and random shock

`ec19ebc` (code + tests: `random_policy` and `random_shock_prob`/
`random_shock_cost` params on `train_commons_harvest`, both default off,
so no existing result changed -- verified against the result_4 exact-match
test, still 12.78), `59e38dc` (unrelated small cleanup, see below), then
`8966469` (script + run + README write-up). Both run under the envy-only
reward setting, same env/seeds/window as the main grid:

- Random policy (agents never consult the Q-table, same 6-action space as
  the real fine condition): 3.83 [3.14, 4.93] final apples -- *more* than
  either the real dummy cell (0.00) or the real fine cell (2.52). No
  learning at all already beats the learned envy-averse policy here.
- Random shock, dummy action, at the real fine-landing rate (0.445/step):
  0.99 [0.77, 1.44] -- above the real dummy floor, below the real fine
  cell, CIs non-overlapping both ways. Matching the rate recovers part of
  the effect, not all of it.

Conclusion written into the README: **no evidence that agents learned
restraint.** The remaining gap (0.99 vs. 2.52) could be the fine's
contingency actually mattering, or could just be that a real fine always
lands on whoever is nearest another agent -- i.e. whoever is in a
contested apple patch -- which would produce the same gap with no agent
ever "choosing" to avoid anything. This experiment has no behavioural
evidence to tell those two apart, so the README doesn't claim restraint.
Also removed the word "rescue" from the Step 4 fine-cost paragraph (it
was describing an effect size, not a return to sustainability).
`results/punishment_controls.csv` has the raw per-seed/episode numbers.

```bash
python experiments/sweep_punishment_controls.py   # ~6 min, 20 runs
```

### Unrelated small cleanup

`59e38dc` -- dropped a stray aside from
`results/predictions/proxy_reward_prediction.md`. Not connected to the
punishment experiment; just tidying, done in its own commit since it
touches an unrelated file.

## Open questions / next steps for Zahra

1. **Please review the README's Result 6 section and `docs/explain.md`**
   -- your full review of the content is still open. Merging to `master`
   only means the code and write-up are now in the main branch; it isn't
   a substitute for you reading it. The three unanticipated findings
   (dummy control not neutral, constant fining in the unshaped baseline,
   and the random-shock/random-policy controls' gap) are exactly the kind
   of thing worth a second pair of eyes on before you'd cite this anywhere.
2. `docs/explain.md`'s 11 professor-question answers are left blank for
   you on purpose -- I'm not filling those in.
3. Nothing is blocking further work. If you want to push on any of the
   "What I'd do next" items (why agents fine so often with no incentive
   to; a less extreme fine cost; the delayed-penalty idea from Result 3;
   logging each fine target's local apple density), say which one and
   I'll pick it up the same way -- prediction first, then build.
4. `punishment-experiment` merged into `master` with a normal merge
   commit, on your instruction. The branch itself still exists and
   wasn't deleted.

## Full reproduction

```bash
pytest -q                                      # 63 tests, ~3 min (one slow regression test included)
pytest -q -k "not result_4"                    # same tests minus the slow one, <5 sec
python experiments/sweep_punishment.py         # ~35 min, writes results/punishment_sweep.{csv,png}
python experiments/sweep_punishment_followups.py   # ~18 min, writes results/punishment_followups.csv
python experiments/sweep_punishment_controls.py    # ~6 min, writes results/punishment_controls.csv
```
