"""Step 4 follow-ups to the punishment experiment (README Result 6).

Exploratory, not confirmatory -- these run only after Step 3's main grid
was committed (see results/punishment_sweep.csv/.png and the commit that
added them). All three follow-ups focus on the main comparison from
results/predictions/punishment_prediction.md: envy-only, fine vs. dummy.

1. Paper's actual trace formula (Hughes et al. 2018 eq. 4: e = gamma*lambda*e
   + r) instead of this repo's original EMA trace. The paper never states
   numeric gamma/lambda values (confirmed by reading the full paper,
   arXiv:1803.08884) -- trace_decay=0.9 here is this repo's own choice, not
   a value taken from the paper. Flagged as such in the printed output and
   the README.
2. Smaller fine costs (target cost 1 and 5, vs. the default 50 used in the
   main grid and matching the paper's own stated value).
3. 10 new seeds (disjoint from the main grid's), same envy-only fine vs.
   dummy comparison, to see whether the small positive effect found in
   Step 3 holds up.

Produces `results/punishment_followups.csv` (one row per seed/episode,
tagged by which follow-up it belongs to). No figure -- these are checks on
the main-grid finding, not a new headline result.
"""
from __future__ import annotations

import csv
import pathlib

from social_dilemma_rl.metrics import bootstrap_ci, iqm
from social_dilemma_rl.train import train_commons_harvest

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"

ENV_KWARGS = dict(n_agents=8, height=8, width=8, initial_apple_density=0.3, regrowth_radius=1, episode_len=200)
N_EPISODES = 150
LAST_N = 20
REGROWTH_RATE = 0.01
N_SEEDS = 10
ENVY_ONLY = dict(use_inequity_aversion=True, inequity_alpha=5.0, inequity_beta=0.0)


def run_cell(label: str, seeds, **kwargs):
    final_apples = []
    rows = []
    for seed in seeds:
        r = train_commons_harvest(
            n_episodes=N_EPISODES, regrowth_rate=REGROWTH_RATE, agent_visibility=True,
            seed=seed, **ENV_KWARGS, **kwargs,
        )
        final_apples.append(sum(r["episode_final_apples"][-LAST_N:]) / LAST_N)
        for ep in range(len(r["episode_final_apples"])):
            rows.append(dict(followup=label, seed=seed, episode=ep, final_apples=r["episode_final_apples"][ep]))
    return rows, final_apples


def _report(label, final_apples):
    val, ci = iqm(final_apples), bootstrap_ci(final_apples, statistic=iqm, seed=0)
    print(f"{label:42}: final apples IQM={val:6.2f} CI=({ci[0]:.2f},{ci[1]:.2f})")
    return val, ci


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    csv_rows = []
    main_seeds = [s * 13 for s in range(N_SEEDS)]
    new_seeds = [(N_SEEDS + s) * 13 for s in range(N_SEEDS)]

    print("1. Paper's trace formula (trace_decay=0.9, NOT a value from the paper -- it states none):")
    rows, dummy_paper = run_cell("paper_trace/dummy", main_seeds, punishment_mode="dummy", trace_update="paper", trace_decay=0.9, **ENVY_ONLY)
    csv_rows += rows
    rows, fine_paper = run_cell("paper_trace/fine", main_seeds, punishment_mode="fine", trace_update="paper", trace_decay=0.9, **ENVY_ONLY)
    csv_rows += rows
    _report("  envy-only, dummy, paper trace", dummy_paper)
    _report("  envy-only, fine,  paper trace", fine_paper)

    print("\n2. Smaller fine costs (target cost 1 and 5, vs. default 50):")
    for target_cost in (1.0, 5.0):
        rows, fine_small = run_cell(f"small_cost_{target_cost:.0f}/fine", main_seeds, punishment_mode="fine", fine_cost_target=target_cost, **ENVY_ONLY)
        csv_rows += rows
        _report(f"  envy-only, fine, target cost={target_cost:.0f}", fine_small)

    print("\n3. 10 new seeds (disjoint from the main grid):")
    rows, dummy_new = run_cell("new_seeds/dummy", new_seeds, punishment_mode="dummy", **ENVY_ONLY)
    csv_rows += rows
    rows, fine_new = run_cell("new_seeds/fine", new_seeds, punishment_mode="fine", **ENVY_ONLY)
    csv_rows += rows
    _report("  envy-only, dummy, new seeds", dummy_new)
    _report("  envy-only, fine,  new seeds", fine_new)

    with open(RESULTS_DIR / "punishment_followups.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["followup", "seed", "episode", "final_apples"])
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"\nWrote {RESULTS_DIR / 'punishment_followups.csv'}.")


if __name__ == "__main__":
    main()
