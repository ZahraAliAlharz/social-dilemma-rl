# Pre-registered prediction: agent-visibility rerun of Result 3

Committed before writing any new code or running any new experiment, so the
commit timestamp is the record that this was fixed in advance.

## Background

README Result 3 found that inequity-averse reward shaping (Hughes et al.,
2018) made the commons collapse faster and more completely instead of
rescuing sustainability, at every penalty weight tested. The stated
hypothesis for why: agents only observe apples, never other agents'
positions, so the inequity penalty changes the reward signal but gives
agents nothing in the observation to condition a different *behaviour* on.

## Prediction

Adding a coarse "how many other agents are nearby" signal to each agent's
observation will narrow or reverse the gap between the baseline and
inequity-aversion settings seen in Result 3 — i.e. inequity aversion will no
longer be uniformly worse than no shaping once agents can see crowding and
react to it. This does not predict inequity aversion will beat baseline,
only that the gap will move in that direction relative to the
no-visibility numbers already reported.

## Primary metric (fixed now, before any run)

Mean final apple count over the last 20 episodes, IQM across seeds — same
metric and same window already used for Result 3, so the new numbers are
directly comparable to the old ones.

## Secondary metric (fixed now, before any run)

Steps-to-collapse: the first within-episode step at which total apples
hits zero (episode_len if it never does), IQM over the last 20 episodes.
Checks whether visibility changes *when* collapse happens, not just
whether the grid ends bare.

## Design (fixed now)

- Same grid, regrowth rate/radius, episode length, and the same 4 reward
  settings (no shaping; inequity aversion alpha=0.1/1.0/5.0) as Result 3 —
  the only change is adding the coarse agent-count observation (bucketed
  0 / 1 / 2+ other agents within view radius) as a new on/off axis.
- 10 seeds per (setting x visibility) cell, not the 4 used in Result 3.
- Report IQM with bootstrap 95% CIs, not just mean ± std.
- Confirm training still converges with the larger observation space
  (visibility bucket multiplies the number of distinct states by 3).
- Whatever the result, it gets reported in the README exactly as it comes
  out — including a repeat of "didn't rescue it" if that's what happens.
