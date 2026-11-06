"""Does cooperation emerge under independent Q-learning, and does that
depend on the incentive structure of the dilemma?

Trains independent Q-learning agents on each of the three iterated matrix
games across several seeds, and plots cooperation rate over training for
each. Produces `results/matrix_game_cooperation.png` and a CSV of the raw
per-episode cooperation rates.
"""
from __future__ import annotations

import csv
import pathlib
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from social_dilemma_rl.train import train_matrix_game

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
GAMES = ["prisoners_dilemma", "stag_hunt", "chicken"]
N_SEEDS = 5
N_EPISODES = 3000
EPISODE_LEN = 50
SMOOTH_WINDOW = 50


def smooth(values, window):
    out = []
    for i in range(len(values)):
        lo = max(0, i - window + 1)
        out.append(sum(values[lo : i + 1]) / (i - lo + 1))
    return out


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    csv_rows = []

    for game in GAMES:
        per_seed_curves = []
        final_rates = []
        for seed in range(N_SEEDS):
            result = train_matrix_game(game=game, n_episodes=N_EPISODES, episode_len=EPISODE_LEN, seed=seed * 7)
            coop = result["episode_cooperation"]
            per_seed_curves.append(smooth(coop, SMOOTH_WINDOW))
            final_rates.append(sum(coop[-200:]) / 200)
            for ep, c in enumerate(coop):
                csv_rows.append({"game": game, "seed": seed, "episode": ep, "cooperation_rate": c})

        mean_curve = [statistics.mean(xs) for xs in zip(*per_seed_curves)]
        ax.plot(mean_curve, label=game.replace("_", " "))
        print(
            f"{game:>20}: final cooperation rate (last 200 eps, mean over {N_SEEDS} seeds) "
            f"= {statistics.mean(final_rates):.3f} +/- {statistics.pstdev(final_rates):.3f}"
        )

    ax.set_xlabel("training episode")
    ax.set_ylabel(f"cooperation rate ({SMOOTH_WINDOW}-episode moving average)")
    ax.set_title("Independent Q-learning in iterated matrix games")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "matrix_game_cooperation.png", dpi=150)

    with open(RESULTS_DIR / "matrix_game_cooperation.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["game", "seed", "episode", "cooperation_rate"])
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"Wrote {RESULTS_DIR / 'matrix_game_cooperation.png'} and companion CSV.")


if __name__ == "__main__":
    main()
