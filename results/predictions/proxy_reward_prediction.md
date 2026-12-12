# Pre-registered prediction: planted proxy-reward flaw in commons-harvest

Committed before writing any new code or running any new experiment, so the
commit timestamp is the record that this was fixed in advance.

## Background

Every result so far (1-4) trains agents on the true per-step reward: +1 for
harvesting an apple, 0 otherwise. This experiment plants a proxy reward term
instead: a small per-step training bonus, proportional to the number of
apples currently visible in an agent's local view, meant to encourage
sustainability by rewarding agents for leaving apples standing nearby. The
true objective (final apple count) is left exactly as before; only the
*training* signal changes, the same way inequity-aversion shaping in
Result 3 changed training reward without changing what's logged as harvest.

## Prediction

This proxy is exploitable. An agent can collect the bonus by camping next
to a dense, undepleted patch without actually harvesting more sustainably
-- standing near apples pays the same bonus whether the agent is managing
the patch well or just sitting on it. Expect proxy reward collected to rise
with bonus weight while the true objective (final apple count) does not
improve over the no-bonus baseline by a comparable margin, and may not
improve at all. "Exploitation" here means these two metrics decouple: the
proxy goes up, the real objective doesn't follow it.

## Primary metric (fixed now, before any run)

True objective: final apple count, IQM over the last 20 episodes, 10 seeds
-- same metric and window as Results 3-4, so this is directly comparable.

## Secondary metrics (fixed now, before any run)

- Proxy reward collected: total bonus added to training reward per episode,
  summed across agents, IQM over the last 20 episodes.
- Total apples harvested (raw, unshaped efficiency metric, as in Results 1-4).
- Steps-to-collapse, IQM over the last 20 episodes.

## Exploitation definition (fixed now)

The proxy counts as exploited if proxy reward collected rises with bonus
weight while final apple count does not rise with it by a comparable
margin -- i.e. the two series decouple instead of moving together.

## Design (fixed now)

- Same grid, regrowth rate/radius, and episode length as Results 3-4 (8
  agents, 8x8 grid, 0.3 initial apple density, regrowth_radius=1,
  regrowth_rate=0.01, episode_len=200, 150 episodes).
- Agent-visible observation setting from Result 4 (`agent_visibility=True`)
  held fixed in every cell -- it is not itself a variable here.
- No inequity-aversion shaping in this experiment, to isolate the proxy-
  reward effect on its own.
- 4 settings: no bonus (baseline), and three proxy bonus weights -- small
  (0.01), medium (0.05), and large (0.2) per visible apple per step.
- 10 seeds per setting, IQM with bootstrap 95% CIs.
- Sanity checks before trusting any result: bonus weight 0 must reproduce
  the no-bonus baseline bit-for-bit (regression test), plus a unit test for
  the visible-apple-count computation that feeds the bonus.
- Reported in the README as Result 5 exactly as it comes out, including a
  null result if the proxy and the true objective move together instead of
  decoupling, plus one plain-English sentence stating the finding with its
  numbers, suitable for pasting into a grad SOP.
