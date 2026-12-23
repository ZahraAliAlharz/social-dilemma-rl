"""Does the envy penalty need punishment to work? For README Result 6.

Pre-registered prediction: results/predictions/punishment_prediction.md
(committed before this script ran). That file fixes the hypothesis, the
primary metric (final apple count IQM, main comparison envy-only
fine-vs-dummy), the secondary metrics (steps-to-collapse, fines
attempted/landed, collective return including fines), and the design
below -- this script only has to implement the design, not choose it.

3x4 grid: action-space setting (no sixth action / dummy / fine) x reward
setting (no penalty / envy-only / guilt-only / both), reusing Result 4's
exact env setup and seeds (same ENV_KWARGS, N_EPISODES, REGROWTH_RATE,
N_SEEDS, and agent_visibility=True as sweep_agent_visibility.py and
sweep_proxy_reward.py). Fine costs at their defaults (self=1, target=50).
Inequity-aversion trace is apples-only (fine_trace_includes_fines=False)
in this main grid -- the paper's actual trace formula and other fine
costs are exploratory follow-ups (Step 4), not run here.

Produces `results/punishment_sweep.png` and a companion CSV (one row per
seed/episode).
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

# Unchanged from sweep_agent_visibility.py / sweep_proxy_reward.py, per the
# pre-registered design ("same grid, regrowth rate/radius, episode length,
# and agent-visible observation setting as Results 3-5").
ENV_KWARGS = dict(n_agents=8, height=8, width=8, initial_apple_density=0.3, regrowth_radius=1, episode_len=200)
N_EPISODES = 150
LAST_N = 20
REGROWTH_RATE = 0.01
N_SEEDS = 10

ACTION_SETTINGS = [
    ("no sixth action", "off"),
    ("dummy", "dummy"),
    ("fine", "fine"),
]
REWARD_SETTINGS = [
    ("no penalty", False, 0.0, 0.0),
    ("envy-only", True, 5.0, 0.0),
    ("guilt-only", True, 0.0, 0.05),
    ("both", True, 5.0, 0.05),
]


def run_cell(action_label: str, punishment_mode: str, reward_label: str, use_ia: bool, alpha: float, beta: float):
    final_apples, steps_to_collapse, fines_attempted, fines_hit, collective_returns = [], [], [], [], []
    rows = []
    for seed in range(N_SEEDS):
        r = train_commons_harvest(
            n_episodes=N_EPISODES,
            regrowth_rate=REGROWTH_RATE,
            agent_visibility=True,
            use_inequity_aversion=use_ia,
            inequity_alpha=alpha,
            inequity_beta=beta,
            punishment_mode=punishment_mode,
            seed=seed * 13,
            **ENV_KWARGS,
        )
        final_apples.append(sum(r["episode_final_apples"][-LAST_N:]) / LAST_N)
        steps_to_collapse.append(sum(r["episode_steps_to_collapse"][-LAST_N:]) / LAST_N)
        fines_attempted.append(sum(r["episode_fines_attempted"][-LAST_N:]) / LAST_N)
        fines_hit.append(sum(r["episode_fines_hit"][-LAST_N:]) / LAST_N)
        collective_returns.append(sum(r["episode_collective_return_with_fines"][-LAST_N:]) / LAST_N)
        for ep in range(len(r["episode_final_apples"])):
            rows.append(
                dict(
                    action_setting=action_label,
                    reward_setting=reward_label,
                    seed=seed,
                    episode=ep,
                    final_apples=r["episode_final_apples"][ep],
                    steps_to_collapse=r["episode_steps_to_collapse"][ep],
                    fines_attempted=r["episode_fines_attempted"][ep],
                    fines_hit=r["episode_fines_hit"][ep],
                    collective_return_with_fines=r["episode_collective_return_with_fines"][ep],
                )
            )
    return rows, final_apples, steps_to_collapse, fines_attempted, fines_hit, collective_returns


def _iqm_ci(values):
    return iqm(values), bootstrap_ci(values, statistic=iqm, seed=0)


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    csv_rows = []
    summary = []  # dicts, one per (action_setting, reward_setting) cell

    for action_label, punishment_mode in ACTION_SETTINGS:
        for reward_label, use_ia, alpha, beta in REWARD_SETTINGS:
            rows, final_apples, steps_to_collapse, fines_attempted, fines_hit, collective_returns = run_cell(
                action_label, punishment_mode, reward_label, use_ia, alpha, beta
            )
            csv_rows.extend(rows)
            apples_iqm, apples_ci = _iqm_ci(final_apples)
            collapse_iqm, collapse_ci = _iqm_ci(steps_to_collapse)
            fines_attempted_iqm, _ = _iqm_ci(fines_attempted)
            fines_hit_iqm, _ = _iqm_ci(fines_hit)
            collective_iqm, collective_ci = _iqm_ci(collective_returns)
            summary.append(
                dict(
                    action_label=action_label, reward_label=reward_label,
                    apples_iqm=apples_iqm, apples_ci=apples_ci,
                    collapse_iqm=collapse_iqm, collapse_ci=collapse_ci,
                    fines_attempted_iqm=fines_attempted_iqm, fines_hit_iqm=fines_hit_iqm,
                    collective_iqm=collective_iqm, collective_ci=collective_ci,
                )
            )
            print(
                f"[{action_label:16}] {reward_label:<10}: final apples IQM={apples_iqm:6.2f} "
                f"CI=({apples_ci[0]:.2f},{apples_ci[1]:.2f})  "
                f"steps-to-collapse IQM={collapse_iqm:6.1f}  "
                f"fines attempted/ep IQM={fines_attempted_iqm:6.2f}  "
                f"fines hit/ep IQM={fines_hit_iqm:6.2f}  "
                f"collective return (w/ fines) IQM={collective_iqm:7.2f}"
            )

    with open(RESULTS_DIR / "punishment_sweep.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "action_setting", "reward_setting", "seed", "episode", "final_apples",
                "steps_to_collapse", "fines_attempted", "fines_hit", "collective_return_with_fines",
            ],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    reward_labels = [label for label, _, _, _ in REWARD_SETTINGS]
    x = range(len(reward_labels))
    width = 0.25
    colors = {"no sixth action": "tab:blue", "dummy": "tab:orange", "fine": "tab:green"}
    offsets = {"no sixth action": -width, "dummy": 0, "fine": width}

    for action_label, _ in ACTION_SETTINGS:
        vals = [s["apples_iqm"] for s in summary if s["action_label"] == action_label]
        errs = [
            [s["apples_iqm"] - s["apples_ci"][0] for s in summary if s["action_label"] == action_label],
            [s["apples_ci"][1] - s["apples_iqm"] for s in summary if s["action_label"] == action_label],
        ]
        ax1.bar([xi + offsets[action_label] for xi in x], vals, width, yerr=errs, capsize=3,
                label=action_label, color=colors[action_label])
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(reward_labels, rotation=20)
    ax1.set_ylabel(f"final apple count IQM (last {LAST_N} eps, 95% CI)")
    ax1.set_title("Sustainability: no sixth action vs. dummy vs. fine")
    ax1.legend(fontsize=8)

    for action_label, _ in ACTION_SETTINGS:
        vals = [s["collapse_iqm"] for s in summary if s["action_label"] == action_label]
        errs = [
            [s["collapse_iqm"] - s["collapse_ci"][0] for s in summary if s["action_label"] == action_label],
            [s["collapse_ci"][1] - s["collapse_iqm"] for s in summary if s["action_label"] == action_label],
        ]
        ax2.bar([xi + offsets[action_label] for xi in x], vals, width, yerr=errs, capsize=3,
                label=action_label, color=colors[action_label])
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(reward_labels, rotation=20)
    ax2.set_ylabel(f"steps-to-collapse IQM (last {LAST_N} eps, 95% CI)")
    ax2.set_title("Timing of collapse")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "punishment_sweep.png", dpi=150)
    print(f"\nWrote {RESULTS_DIR / 'punishment_sweep.png'} and companion CSV.")


if __name__ == "__main__":
    main()
