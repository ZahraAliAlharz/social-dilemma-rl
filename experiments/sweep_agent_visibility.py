"""Rerun of Result 3 (README) with a coarse agent-visibility observation added.

Pre-registered prediction: results/predictions/agent_visibility_prediction.md
(committed before this script existed). That file fixes the hypothesis, the
primary metric (final apple count IQM), the secondary metric
(steps-to-collapse IQM), and the design below -- this script only has to
implement the design, not choose it.

Same grid, regrowth rate, episode length, and the same 4 reward settings as
the original `run_inequity_aversion_comparison` in sweep_commons_harvest.py.
The only change: agent_visibility on vs. off as a new axis, and 10 seeds
per cell instead of 4. Reports IQM with bootstrap 95% CIs rather than
mean +/- std, and prints the Q-table size growth so the "does it still
converge with a bigger state space" guardrail has an answer on record.

Produces `results/agent_visibility_sweep.png` and a companion CSV.
"""
from __future__ import annotations

import csv
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from social_dilemma_rl.metrics import bootstrap_ci, iqm
from social_dilemma_rl.train import train_commons_harvest

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"

# Unchanged from sweep_commons_harvest.py's run_inequity_aversion_comparison,
# per the pre-registered design ("change nothing else").
ENV_KWARGS = dict(n_agents=8, height=8, width=8, initial_apple_density=0.3, regrowth_radius=1, episode_len=200)
N_EPISODES = 150
LAST_N = 20
REGROWTH_RATE = 0.01  # inside the collapse regime found in Result 2
N_SEEDS = 10  # the pre-registered design calls for 10, not the original 4
SETTINGS = [
    ("no shaping", False, 0.0, 0.0),
    ("alpha=0.1", True, 0.1, 0.002),
    ("alpha=1.0", True, 1.0, 0.02),
    ("alpha=5.0", True, 5.0, 0.1),
]

# View radius is the env default (2), so the un-augmented patch is 5x5 = 25
# binary cells -> 2**25 nominal distinct patches. Adding the 3-way visibility
# bucket multiplies that by 3. Only a tiny fraction is ever reachable in an
# 8x8 grid, but this is the nominal growth the guardrail asks to report.
PATCH_CELLS = 5 * 5
NOMINAL_STATES_WITHOUT_VISIBILITY = 2 ** PATCH_CELLS
NOMINAL_STATES_WITH_VISIBILITY = NOMINAL_STATES_WITHOUT_VISIBILITY * 3


def run_cell(label: str, use_ia: bool, alpha: float, beta: float, agent_visibility: bool):
    final_apples, steps_to_collapse, q_table_sizes = [], [], []
    rows = []
    for seed in range(N_SEEDS):
        r = train_commons_harvest(
            n_episodes=N_EPISODES,
            regrowth_rate=REGROWTH_RATE,
            use_inequity_aversion=use_ia,
            inequity_alpha=alpha,
            inequity_beta=beta,
            agent_visibility=agent_visibility,
            seed=seed * 13,
            **ENV_KWARGS,
        )
        final_apples.append(sum(r["episode_final_apples"][-LAST_N:]) / LAST_N)
        steps_to_collapse.append(sum(r["episode_steps_to_collapse"][-LAST_N:]) / LAST_N)
        q_table_sizes.append(max(r["q_table_sizes"]))
        for ep, (a, s) in enumerate(zip(r["episode_final_apples"], r["episode_steps_to_collapse"])):
            rows.append(
                dict(
                    setting=label,
                    agent_visibility=agent_visibility,
                    seed=seed,
                    episode=ep,
                    final_apples=a,
                    steps_to_collapse=s,
                )
            )
    return rows, final_apples, steps_to_collapse, q_table_sizes


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    csv_rows = []
    summary = []  # (label, visibility, apples_iqm, apples_ci, collapse_iqm, collapse_ci, max_q_table_size)

    for visibility in (False, True):
        for label, use_ia, alpha, beta in SETTINGS:
            rows, final_apples, steps_to_collapse, q_table_sizes = run_cell(label, use_ia, alpha, beta, visibility)
            csv_rows.extend(rows)
            apples_iqm = iqm(final_apples)
            apples_ci = bootstrap_ci(final_apples, statistic=iqm, seed=0)
            collapse_iqm = iqm(steps_to_collapse)
            collapse_ci = bootstrap_ci(steps_to_collapse, statistic=iqm, seed=0)
            summary.append((label, visibility, apples_iqm, apples_ci, collapse_iqm, collapse_ci, max(q_table_sizes)))
            tag = "visible" if visibility else "blind"
            print(
                f"[{tag:7}] {label:<10}: final apples IQM={apples_iqm:6.2f} "
                f"CI=({apples_ci[0]:.2f},{apples_ci[1]:.2f})  "
                f"steps-to-collapse IQM={collapse_iqm:6.1f} "
                f"CI=({collapse_ci[0]:.1f},{collapse_ci[1]:.1f})  "
                f"max Q-table size={max(q_table_sizes)}"
            )

    print(
        f"\nNominal state count: {NOMINAL_STATES_WITHOUT_VISIBILITY:.3g} without visibility, "
        f"{NOMINAL_STATES_WITH_VISIBILITY:.3g} with it (x3). Max Q-table size actually reached "
        f"per setting is printed above and stays far below either nominal count, since only a "
        f"small fraction of patches are ever visited on an 8x8 grid."
    )

    with open(RESULTS_DIR / "agent_visibility_sweep.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["setting", "agent_visibility", "seed", "episode", "final_apples", "steps_to_collapse"])
        writer.writeheader()
        writer.writerows(csv_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    labels = [label for label, _, _, _ in SETTINGS]
    x = range(len(labels))
    width = 0.35
    for visibility, offset, color in ((False, -width / 2, "tab:blue"), (True, width / 2, "tab:orange")):
        apples_vals = [s[2] for s in summary if s[1] == visibility]
        apples_errs = [[s[2] - s[3][0] for s in summary if s[1] == visibility], [s[3][1] - s[2] for s in summary if s[1] == visibility]]
        ax1.bar([xi + offset for xi in x], apples_vals, width, yerr=apples_errs, capsize=3,
                label="agent-visible" if visibility else "blind (Result 3)", color=color)

    ax1.set_xticks(list(x))
    ax1.set_xticklabels(labels, rotation=20)
    ax1.set_ylabel(f"final apple count IQM (last {LAST_N} eps, 95% CI)")
    ax1.set_title("Sustainability: blind vs. agent-visible")
    ax1.legend(fontsize=8)

    for visibility, offset, color in ((False, -width / 2, "tab:blue"), (True, width / 2, "tab:orange")):
        collapse_vals = [s[4] for s in summary if s[1] == visibility]
        collapse_errs = [[s[4] - s[5][0] for s in summary if s[1] == visibility], [s[5][1] - s[4] for s in summary if s[1] == visibility]]
        ax2.bar([xi + offset for xi in x], collapse_vals, width, yerr=collapse_errs, capsize=3,
                label="agent-visible" if visibility else "blind (Result 3)", color=color)
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(labels, rotation=20)
    ax2.set_ylabel(f"steps-to-collapse IQM (last {LAST_N} eps, 95% CI)")
    ax2.set_title("Timing of collapse: blind vs. agent-visible")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "agent_visibility_sweep.png", dpi=150)
    print(f"\nWrote {RESULTS_DIR / 'agent_visibility_sweep.png'} and companion CSV.")


if __name__ == "__main__":
    main()
