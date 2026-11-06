"""Two questions about the spatial commons-harvest dilemma:

1. Is there a regrowth-rate threshold below which the shared resource
   collapses under independent, self-interested harvesting?
2. Does Hughes et al. (2018)-style inequity-averse reward shaping rescue
   sustainability, the way it does in the original (image-observation,
   agent-visible) Sequential Social Dilemma suite?

Produces `results/commons_harvest_regrowth_sweep.png` and
`results/commons_harvest_inequity_aversion.png`, plus companion CSVs.
"""
from __future__ import annotations

import csv
import pathlib
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from social_dilemma_rl.train import train_commons_harvest

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"

# A small, scarce grid: 8x8 = 64 cells shared by 8 agents, apples only
# regrow near existing apples (regrowth_radius=1), so a fully-harvested
# neighbourhood has no path back within an episode.
ENV_KWARGS = dict(n_agents=8, height=8, width=8, initial_apple_density=0.3, regrowth_radius=1, episode_len=200)
N_EPISODES = 150
N_SEEDS = 4
LAST_N = 20


def run_regrowth_sweep() -> None:
    rates = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08]
    csv_rows = []
    means, stds = [], []

    for rate in rates:
        finals = []
        for seed in range(N_SEEDS):
            r = train_commons_harvest(n_episodes=N_EPISODES, regrowth_rate=rate, seed=seed * 11, **ENV_KWARGS)
            last = r["episode_final_apples"][-LAST_N:]
            finals.append(statistics.mean(last))
            for ep, a in enumerate(r["episode_final_apples"]):
                csv_rows.append({"regrowth_rate": rate, "seed": seed, "episode": ep, "final_apples": a})
        means.append(statistics.mean(finals))
        stds.append(statistics.pstdev(finals))
        print(f"regrowth_rate={rate:<6}: mean final apples (last {LAST_N} eps) = {means[-1]:.2f} +/- {stds[-1]:.2f}")

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.errorbar(rates, means, yerr=stds, marker="o", capsize=4)
    ax.set_xlabel("per-neighbour regrowth rate")
    ax.set_ylabel(f"mean final apple count (last {LAST_N} episodes)")
    ax.set_title("Commons collapse under independent Q-learning harvesters")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "commons_harvest_regrowth_sweep.png", dpi=150)

    with open(RESULTS_DIR / "commons_harvest_regrowth_sweep.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["regrowth_rate", "seed", "episode", "final_apples"])
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"Wrote {RESULTS_DIR / 'commons_harvest_regrowth_sweep.png'} and companion CSV.")


def run_inequity_aversion_comparison() -> None:
    regrowth_rate = 0.01  # inside the collapse regime found above
    settings = [
        ("no shaping", False, 0.0, 0.0),
        ("alpha=0.1", True, 0.1, 0.002),
        ("alpha=1.0", True, 1.0, 0.02),
        ("alpha=5.0", True, 5.0, 0.1),
    ]
    csv_rows = []
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    labels, mean_final_apples, mean_total_harvest = [], [], []
    for label, use_ia, alpha, beta in settings:
        harvest_curves, apple_finals = [], []
        for seed in range(N_SEEDS):
            r = train_commons_harvest(
                n_episodes=N_EPISODES,
                regrowth_rate=regrowth_rate,
                use_inequity_aversion=use_ia,
                inequity_alpha=alpha,
                inequity_beta=beta,
                seed=seed * 13,
                **ENV_KWARGS,
            )
            harvest_curves.append(r["episode_total_harvest"])
            apple_finals.append(statistics.mean(r["episode_final_apples"][-LAST_N:]))
            for ep, (h, a) in enumerate(zip(r["episode_total_harvest"], r["episode_final_apples"])):
                csv_rows.append({"setting": label, "seed": seed, "episode": ep, "total_harvest": h, "final_apples": a})
        mean_curve = [statistics.mean(xs) for xs in zip(*harvest_curves)]
        ax1.plot(mean_curve, label=label)
        labels.append(label)
        mean_final_apples.append(statistics.mean(apple_finals))
        mean_total_harvest.append(statistics.mean([statistics.mean(c[-LAST_N:]) for c in harvest_curves]))
        print(f"{label:<12}: mean final apples (last {LAST_N} eps) = {mean_final_apples[-1]:.2f}")

    ax1.set_xlabel("training episode")
    ax1.set_ylabel("total harvest per episode")
    ax1.set_title("Total harvest over training")
    ax1.legend(fontsize=8)

    ax2.bar(labels, mean_final_apples, color="tab:orange")
    ax2.set_ylabel(f"mean final apple count (last {LAST_N} eps)")
    ax2.set_title("Sustainability by reward-shaping setting")
    ax2.tick_params(axis="x", rotation=20)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "commons_harvest_inequity_aversion.png", dpi=150)

    with open(RESULTS_DIR / "commons_harvest_inequity_aversion.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["setting", "seed", "episode", "total_harvest", "final_apples"])
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"Wrote {RESULTS_DIR / 'commons_harvest_inequity_aversion.png'} and companion CSV.")


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    run_regrowth_sweep()
    run_inequity_aversion_comparison()


if __name__ == "__main__":
    main()
