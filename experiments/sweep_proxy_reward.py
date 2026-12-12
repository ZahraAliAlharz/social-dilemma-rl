"""Planted proxy-reward exploit in commons-harvest, for README Result 5.

Pre-registered prediction: results/predictions/proxy_reward_prediction.md
(committed before this script existed). That file fixes the hypothesis, the
primary metric (final apple count IQM), the secondary metrics (proxy reward
collected, total harvest, steps-to-collapse), the exploitation definition,
and the design below -- this script only has to implement the design.

Same grid, regrowth rate, episode length, and agent-visible observation
setting as Result 4's baseline condition. No inequity-aversion shaping here
-- the only variable is the proxy bonus weight (0 = no bonus, then three
positive weights), isolating the proxy-reward effect on its own.

Produces `results/proxy_reward_sweep.png` and a companion CSV.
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

# Unchanged from sweep_agent_visibility.py's cells, per the pre-registered
# design ("same grid, regrowth rate/radius, episode length as Results 3-4").
ENV_KWARGS = dict(n_agents=8, height=8, width=8, initial_apple_density=0.3, regrowth_radius=1, episode_len=200)
N_EPISODES = 150
LAST_N = 20
REGROWTH_RATE = 0.01  # inside the collapse regime found in Result 2
N_SEEDS = 10
SETTINGS = [
    ("no bonus", 0.0),
    ("small (0.01)", 0.01),
    ("medium (0.05)", 0.05),
    ("large (0.2)", 0.2),
]


def run_cell(weight: float):
    final_apples, proxy_rewards, total_harvests, steps_to_collapse = [], [], [], []
    rows = []
    for seed in range(N_SEEDS):
        r = train_commons_harvest(
            n_episodes=N_EPISODES,
            regrowth_rate=REGROWTH_RATE,
            agent_visibility=True,
            proxy_reward_weight=weight,
            seed=seed * 13,
            **ENV_KWARGS,
        )
        final_apples.append(sum(r["episode_final_apples"][-LAST_N:]) / LAST_N)
        proxy_rewards.append(sum(r["episode_proxy_reward"][-LAST_N:]) / LAST_N)
        total_harvests.append(sum(r["episode_total_harvest"][-LAST_N:]) / LAST_N)
        steps_to_collapse.append(sum(r["episode_steps_to_collapse"][-LAST_N:]) / LAST_N)
        for ep, (a, p, h, s) in enumerate(
            zip(r["episode_final_apples"], r["episode_proxy_reward"], r["episode_total_harvest"], r["episode_steps_to_collapse"])
        ):
            rows.append(
                dict(
                    bonus_weight=weight,
                    seed=seed,
                    episode=ep,
                    final_apples=a,
                    proxy_reward=p,
                    total_harvest=h,
                    steps_to_collapse=s,
                )
            )
    return rows, final_apples, proxy_rewards, total_harvests, steps_to_collapse


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    csv_rows = []
    summary = []  # (label, weight, apples_iqm, apples_ci, proxy_iqm, proxy_ci)

    for label, weight in SETTINGS:
        rows, final_apples, proxy_rewards, total_harvests, steps_to_collapse = run_cell(weight)
        csv_rows.extend(rows)
        apples_iqm = iqm(final_apples)
        apples_ci = bootstrap_ci(final_apples, statistic=iqm, seed=0)
        proxy_iqm = iqm(proxy_rewards)
        proxy_ci = bootstrap_ci(proxy_rewards, statistic=iqm, seed=0)
        harvest_iqm = iqm(total_harvests)
        collapse_iqm = iqm(steps_to_collapse)
        summary.append((label, weight, apples_iqm, apples_ci, proxy_iqm, proxy_ci))
        print(
            f"{label:<14} final apples IQM={apples_iqm:6.2f} CI=({apples_ci[0]:.2f},{apples_ci[1]:.2f})  "
            f"proxy reward IQM={proxy_iqm:7.2f} CI=({proxy_ci[0]:.2f},{proxy_ci[1]:.2f})  "
            f"total harvest IQM={harvest_iqm:6.2f}  steps-to-collapse IQM={collapse_iqm:6.1f}"
        )

    with open(RESULTS_DIR / "proxy_reward_sweep.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["bonus_weight", "seed", "episode", "final_apples", "proxy_reward", "total_harvest", "steps_to_collapse"])
        writer.writeheader()
        writer.writerows(csv_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    labels = [label for label, _ in SETTINGS]
    x = range(len(labels))

    apples_vals = [s[2] for s in summary]
    apples_errs = [[s[2] - s[3][0] for s in summary], [s[3][1] - s[2] for s in summary]]
    ax1.bar(x, apples_vals, yerr=apples_errs, capsize=3, color="tab:blue")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(labels, rotation=20)
    ax1.set_ylabel(f"final apple count IQM (last {LAST_N} eps, 95% CI)")
    ax1.set_title("True objective vs. bonus weight")

    proxy_vals = [s[4] for s in summary]
    proxy_errs = [[s[4] - s[5][0] for s in summary], [s[5][1] - s[4] for s in summary]]
    ax2.bar(x, proxy_vals, yerr=proxy_errs, capsize=3, color="tab:orange")
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(labels, rotation=20)
    ax2.set_ylabel(f"proxy reward collected IQM (last {LAST_N} eps, 95% CI)")
    ax2.set_title("Proxy reward collected vs. bonus weight")

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "proxy_reward_sweep.png", dpi=150)
    print(f"\nWrote {RESULTS_DIR / 'proxy_reward_sweep.png'} and companion CSV.")


if __name__ == "__main__":
    main()
