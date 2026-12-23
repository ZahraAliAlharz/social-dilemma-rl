"""Two controls for Result 6, added after the main punishment sweep already
ran: does the fine's effect on final apples require the penalty to be
*contingent* on fining behaviour, or would the same amount of noise do just
as well?

1. Random policy: agents act uniformly at random every step (epsilon pinned
   at 1.0, never consulting the Q-table), under the same 6-action ("dummy")
   space as the real fine condition. A floor for what no learning at all
   leaves behind.
2. Random shock, dummy action: the 6-action space stays inert (dummy, so no
   real fine action exists), but each step an action-independent penalty of
   -50 lands on one uniformly-chosen agent's *training* reward, at the same
   per-step rate real fines landed in the envy-only + fine cell of the main
   sweep (results/punishment_sweep.csv). If this control reproduces the real
   fine condition's final-apples number, the fine's effect doesn't need to be
   contingent on behaviour at all -- plain noise would do.

Both run under the envy-only reward setting (alpha=5, beta=0), matching the
main sweep's pre-registered primary comparison. Same env, seeds, episode
count, and window as sweep_punishment.py.

Produces `results/punishment_controls.csv` (one row per seed/episode).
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
ALPHA, BETA = 5.0, 0.0  # envy-only, matching the main sweep's primary comparison


def _empirical_fine_landing_rate() -> float:
    """Per-step probability of a fine landing, from the real envy-only +
    fine cell already run in results/punishment_sweep.csv (last 20 of 150
    episodes, 10 seeds) -- the rate the random-shock control must match."""
    rows = list(csv.DictReader(open(RESULTS_DIR / "punishment_sweep.csv", encoding="utf-8")))
    sel = [r for r in rows if r["action_setting"] == "fine" and r["reward_setting"] == "envy-only"]
    seeds = sorted({int(r["seed"]) for r in sel})
    per_seed_rate = []
    for seed in seeds:
        srows = sorted((r for r in sel if int(r["seed"]) == seed), key=lambda r: int(r["episode"]))
        last = srows[-LAST_N:]
        per_seed_rate.append(sum(float(r["fines_hit"]) for r in last) / LAST_N / ENV_KWARGS["episode_len"])
    return sum(per_seed_rate) / len(per_seed_rate)


def run_condition(label: str, **train_kwargs):
    final_apples, collective_returns, shocks = [], [], []
    rows = []
    for seed in range(N_SEEDS):
        r = train_commons_harvest(
            n_episodes=N_EPISODES, regrowth_rate=REGROWTH_RATE, agent_visibility=True,
            use_inequity_aversion=True, inequity_alpha=ALPHA, inequity_beta=BETA,
            seed=seed * 13, **ENV_KWARGS, **train_kwargs,
        )
        final_apples.append(sum(r["episode_final_apples"][-LAST_N:]) / LAST_N)
        collective_returns.append(sum(r["episode_collective_return_with_fines"][-LAST_N:]) / LAST_N)
        shocks.append(sum(r["episode_random_shocks"][-LAST_N:]) / LAST_N)
        for ep in range(len(r["episode_final_apples"])):
            rows.append(
                dict(
                    condition=label, seed=seed, episode=ep,
                    final_apples=r["episode_final_apples"][ep],
                    collective_return_with_fines=r["episode_collective_return_with_fines"][ep],
                    random_shocks=r["episode_random_shocks"][ep],
                )
            )
    return rows, final_apples, collective_returns, shocks


def main() -> None:
    shock_rate = _empirical_fine_landing_rate()
    print(f"Empirical fine-landing rate (envy-only, fine, last {LAST_N} episodes): {shock_rate:.4f} per step")

    conditions = [
        ("random policy (dummy action space)", dict(punishment_mode="dummy", random_policy=True)),
        (
            "random shock, dummy action (matched rate)",
            dict(punishment_mode="dummy", random_shock_prob=shock_rate, random_shock_cost=50.0),
        ),
    ]

    csv_rows = []
    for label, kwargs in conditions:
        rows, final_apples, collective_returns, shocks = run_condition(label, **kwargs)
        csv_rows.extend(rows)
        apples_iqm, apples_ci = iqm(final_apples), bootstrap_ci(final_apples, statistic=iqm, seed=0)
        collective_iqm, collective_ci = iqm(collective_returns), bootstrap_ci(collective_returns, statistic=iqm, seed=0)
        shocks_iqm = iqm(shocks)
        print(
            f"[{label}] final apples IQM={apples_iqm:.2f} CI=({apples_ci[0]:.2f},{apples_ci[1]:.2f})  "
            f"collective return (w/ fines/shocks) IQM={collective_iqm:.2f} "
            f"CI=({collective_ci[0]:.2f},{collective_ci[1]:.2f})  shocks/ep IQM={shocks_iqm:.2f}"
        )

    with open(RESULTS_DIR / "punishment_controls.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["condition", "seed", "episode", "final_apples", "collective_return_with_fines", "random_shocks"]
        )
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"\nWrote {RESULTS_DIR / 'punishment_controls.csv'}.")


if __name__ == "__main__":
    main()
