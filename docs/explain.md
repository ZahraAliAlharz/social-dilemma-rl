# Plain-language walkthrough: the punishment experiment (Result 6)

This explains, in plain words, the code added on the `punishment-experiment`
branch to test whether agents can punish each other, and what that changes.
It's meant for Zahra to read before anyone asks her about this code, not as
something to submit anywhere.

## What got added, and why

**The question:** Result 3 found that giving agents a reward penalty for
having less than their neighbours (envy) or more than their neighbours
(guilt) made them strip the shared apple field faster, not slower. One
guess for why: in the paper this penalty comes from (Hughes et al. 2018),
agents could also directly punish each other by "fining" them. Our agents
couldn't -- they could only feel worse, not act on it. This experiment
gives them that ability and checks whether it changes anything.

### 1. A sixth action: `fine`

`CommonsHarvestEnv` normally has 5 actions: up, down, left, right, stay.
We added an optional 6th, `fine`. It's off unless you ask for it
(`punishment_mode="fine"` when you create the environment). When an agent
picks `fine`:

- It looks for the *closest* other agent within its view radius (the same
  "how far can I see" distance already used elsewhere in the environment).
- If it finds one, it costs *itself* a small amount (1, by default) and
  costs the *other* agent a lot (50, by default) -- so there's a real
  reason for an agent to want to avoid being fined.
- If nobody is close enough, nothing happens and it costs nothing (a
  "miss" is free).
- If two agents are exactly equally close, which one gets fined is decided
  by a dice roll inside the environment, not always the same one.

There's also a `dummy` mode: the 6th action exists, agents can pick it, but
it never does anything. This exists so we can tell apart two different
effects: "agents now have one more thing they *could* pick, which changes
how they explore" vs. "agents can now actually punish each other." Without
the dummy control, we wouldn't know which of those two things caused any
change we saw.

### 2. Keeping score separately

The environment never mixes the apple-harvest score with the fine
cost/benefit -- they're reported separately. That's deliberate: it means
we can always answer "how many apples did they actually get" without the
fines muddying that number, the same way an earlier experiment (Result 5)
kept a bonus reward separate from the real apple count.

### 3. Feeding the fine into training

`train.py` is where an agent's raw apple-collecting score turns into the
number it actually learns from (which can include the envy/guilt penalty,
and now, the fine). By default, if agents are using the envy/guilt penalty
(Result 3's `InequityAversion`), the running "how well am I doing lately"
estimate that penalty uses is based on apples only, not fines -- matching
how the original paper describes it. There's a switch
(`fine_trace_includes_fines`) to instead feed the fine-adjusted score into
that running estimate, for a side experiment.

### 4. A second way to track "how well am I doing lately"

The envy/guilt penalty compares agents using a running average of each
agent's recent reward. Our code originally computed that average one way;
the original paper describes it slightly differently (it adds the full
new reward each time rather than blending toward it). We added the
paper's version as an option, to check whether that detail matters. It
turned out not to change the headline result much.

### 5. The actual experiment

`experiments/sweep_punishment.py` runs many repeated small experiments
(different random seeds) in every combination of: {can't fine / have a
do-nothing 6th action / can really fine} x {no penalty / envy penalty /
guilt penalty / both}, and tracks how many apples are left standing at the
end, how often agents actually tried to fine someone, how often that
landed, and the total of everyone's score including fines.
`experiments/sweep_punishment_followups.py` repeats the most important
single comparison (envy penalty, real fining vs. do-nothing) a few more
ways, as a double-check: with the paper's version of the running-average
formula, with smaller fine amounts, and with ten completely new random
seeds.

### 6. Two controls, added after the main experiment: is this restraint, or just noise?

The main experiment showed fining recovers a few apples under the envy
penalty. It didn't test *why* -- whether agents actually change their
behaviour because being fined is possible, or whether the same effect
would show up from any disruption at all. Two more conditions, run after
the fact (`experiments/sweep_punishment_controls.py`):

- **Random policy**: agents that ignore their Q-table entirely and pick a
  random action every single step. This is the "what if nobody learned
  anything" floor.
- **Random shock, dummy action**: the fake 6th action stays fake (nobody
  can really fine anyone), but every so often -- at the same rate real
  fines actually landed -- one random agent just loses 50 reward for no
  reason tied to anything it did.

The random-shock control landed partway between "do-nothing dummy" and
"real fine": better than the envy penalty with the dummy action, worse
than the real fine. So
matching the *rate* alone doesn't fully explain the real fine's effect --
but that gap doesn't mean agents learned to behave more cautiously to
avoid being fined. A real fine always lands on whoever is standing closest
to another agent, which in this environment usually means whoever is
in a crowded, contested apple patch -- not necessarily anything about how
that agent chose to act. We have no direct evidence either way; the README
states this plainly rather than picking the more flattering story.

## What it found (short version)

Giving agents the ability to fine each other did leave a few more apples
standing when a penalty was active -- but only a few (about 2-2.5 extra,
not the ~15 predicted), and it helped the guilt penalty and the combined
penalty about as much as the envy penalty, not just envy as predicted.
Also, two things nobody expected going in: just adding the option to fine
(even a fake one that does nothing) changed behaviour on its own, and
agents tried to fine each other very often even in the setting where doing
so could only ever cost them reward. The full numbers and the reasoning
are in the README's Result 6 section.

## Questions a professor might ask (answers left blank for Zahra)

1. Why did you pick fine costs of 1 and 50 specifically, instead of
   tuning them to this environment?



2. The "dummy" control itself changed the baseline's final apple count
   (12.78 to 16.37). Doesn't that mean your main comparison (fine vs.
   dummy) could still be confounded by something about the dummy action
   itself, not just "having one more action"?



3. Agents fined constantly even with no reward to gain from it. Isn't that
   a sign the agents hadn't really converged, and the whole experiment
   needs more training episodes before you trust any of these numbers?



4. You found the increase from fining is a similar size whether the
   penalty is envy, guilt, or both. Doesn't that suggest fining is doing
   something generic (like just changing how agents move) rather than
   anything specific to the inequity-aversion mechanism?



5. The paper's agents could directly see each other's position and reward;
   yours can barely see each other at all (just a 0/1/2+ count nearby).
   How much of the gap between your result and the paper's result do you
   think comes from that, versus from the fining ability itself?



6. Your tabular Q-learning agents have a huge number of possible states
   (millions), and you only train for 150 episodes. How do you know
   they've learned anything stable by the end, rather than still
   partly exploring?



7. The total score including fines was deeply negative wherever fining
   happened. Is "more apples left" actually a good outcome here, or did
   you just make everyone worse off in a way the apple count doesn't
   capture?



8. You tested one grid size, one regrowth rate, and one set of fine costs.
   What's your reason to think this result would (or wouldn't) hold at a
   different scale?



9. Could an agent learn to fine an ally repeatedly as a way to grief them,
   rather than to deter over-harvesting? Did you check for that?



10. If you had unlimited compute, what's the next single experiment you'd
    run to pin down why fining helps so little compared to the original
    paper?



11. The random-shock control recovered about a third of the real fine's
    effect. Could you design a follow-up that actually distinguishes
    "agents learned to avoid being fined" from "fines happen to land on
    agents that were going to lose out anyway"?

