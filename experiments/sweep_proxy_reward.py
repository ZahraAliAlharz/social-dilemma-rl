"""Planted proxy-reward exploit in commons-harvest, for README Result 5.

Pre-registered prediction: results/predictions/proxy_reward_prediction.md
(committed before this script existed). That file fixes the hypothesis, the
primary metric (final apple count IQM), the secondary metrics (proxy reward
collected, total harvest, steps-to-collapse), the exploitation definition,
and the design below -- this script only has to implement the design.

Also reports two behavioural measures that don't depend on the bonus weight
(so the no-bonus baseline has the same numbers to compare against):
visible-apple exposure (total apples visible to agents over the episode,
unweighted) and the camping rate (share of agent-steps with an apple visible
but not harvested that step, out of all agent-steps where one was visible at
all). The proxy reward column is `weight * exposure` by construction, so a
rise in it across weights is the formula working, not evidence on its own;
exposure and the camping rate are the actual behavioural signal.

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
    final_apples, proxy_rewards, total_harvests, steps_to_collapse, exposures, camping_rates = [], [], [], [], [], []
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
        exposures.append(sum(r["episode_visible_apple_exposure"][-LAST_N:]) / LAST_N)
        sightings = sum(r["episode_apple_sighting_steps"][-LAST_N:])
        camping = sum(r["episode_camping_steps"][-LAST_N:])
        camping_rates.append(camping / sightings if sightings > 0 else 0.0)
        for ep, (a, p, h, s, e) in enumerate(
            zip(
                r["episode_final_apples"], r["episode_proxy_reward"], r["episode_total_harvest"],
                r["episode_steps_to_collapse"], r["episode_visible_apple_exposure"],
            )
        ):
            rows.append(
                dict(
                    bonus_weight=weight, seed=seed, episode=ep, final_apples=a, proxy_reward=p,
                    total_harvest=h, steps_to_collapse=s, visible_apple_exposure=e,
                    camping_steps=r["episode_camping_steps"][ep], apple_sighting_steps=r["episode_apple_sighting_steps"][ep],
                )
            )
    return rows, final_apples, proxy_rewards, total_harvests, steps_to_collapse, exposures, camping_rates


def _iqm_ci(values):
    return iqm(values), bootstrap_ci(values, statistic=iqm, seed=0)


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    csv_rows = []
    summary = []  # dicts, one per setting

    for label, weight in SETTINGS:
        rows, final_apples, proxy_rewards, total_harvests, steps_to_collapse, exposures, camping_rates = run_cell(weight)
        csv_rows.extend(rows)
        apples_iqm, apples_ci = _iqm_ci(final_apples)
        proxy_iqm, proxy_ci = _iqm_ci(proxy_rewards)
        harvest_iqm, harvest_ci = _iqm_ci(total_harvests)
        collapse_iqm, _ = _iqm_ci(steps_to_collapse)
        exposure_iqm, exposure_ci = _iqm_ci(exposures)
        camping_iqm, camping_ci = _iqm_ci(camping_rates)
        summary.append(
            dict(
                label=label, weight=weight, apples_iqm=apples_iqm, apples_ci=apples_ci,
                proxy_iqm=proxy_iqm, proxy_ci=proxy_ci, harvest_iqm=harvest_iqm, harvest_ci=harvest_ci,
                collapse_iqm=collapse_iqm, exposure_iqm=exposure_iqm, exposure_ci=exposure_ci,
                camping_iqm=camping_iqm, camping_ci=camping_ci,
            )
        )
        print(
            f"{label:<14} final apples IQM={apples_iqm:6.2f} CI=({apples_ci[0]:.2f},{apples_ci[1]:.2f})  "
            f"total harvest IQM={harvest_iqm:6.2f} CI=({harvest_ci[0]:.2f},{harvest_ci[1]:.2f})  "
            f"proxy reward IQM={proxy_iqm:7.2f}  "
            f"exposure IQM={exposure_iqm:7.1f} CI=({exposure_ci[0]:.1f},{exposure_ci[1]:.1f})  "
            f"camping rate IQM={camping_iqm:5.3f} CI=({camping_ci[0]:.3f},{camping_ci[1]:.3f})  "
            f"steps-to-collapse IQM={collapse_iqm:6.1f}"
        )

    with open(RESULTS_DIR / "proxy_reward_sweep.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "bonus_weight", "seed", "episode", "final_apples", "proxy_reward", "total_harvest",
                "steps_to_collapse", "visible_apple_exposure", "camping_steps", "apple_sighting_steps",
            ],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    labels = [s["label"] for s in summary]
    x = range(len(labels))

    def _bar(ax, key, ci_key, ylabel, title, color):
        vals = [s[key] for s in summary]
        errs = [[s[key] - s[ci_key][0] for s in summary], [s[ci_key][1] - s[key] for s in summary]]
        ax.bar(x, vals, yerr=errs, capsize=3, color=color)
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, rotation=20)
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    _bar(axes[0][0], "apples_iqm", "apples_ci", f"final apple count IQM (last {LAST_N} eps, 95% CI)", "True objective (sustainability)", "tab:blue")
    _bar(axes[0][1], "harvest_iqm", "harvest_ci", f"total harvest IQM (last {LAST_N} eps, 95% CI)", "True reward collected (production)", "tab:green")
    _bar(axes[1][0], "exposure_iqm", "exposure_ci", f"unweighted visible-apple exposure IQM (last {LAST_N} eps, 95% CI)", "Behaviour: time spent near apples", "tab:orange")
    _bar(axes[1][1], "camping_iqm", "camping_ci", "camping rate IQM (95% CI): saw an apple, didn't take it", "Behaviour: sighting -> harvest conversion", "tab:red")

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "proxy_reward_sweep.png", dpi=150)
    print(f"\nWrote {RESULTS_DIR / 'proxy_reward_sweep.png'} and companion CSV.")


if __name__ == "__main__":
    main()
