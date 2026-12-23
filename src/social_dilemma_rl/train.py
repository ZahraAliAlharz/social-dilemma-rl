"""Training loops for both environments, plus a small CLI for a single run.

These functions are the shared core used both by ad-hoc runs from the
command line and by the sweep scripts in ``experiments/`` that generate the
figures in the README.
"""
from __future__ import annotations

import argparse
import json
import random
from typing import Any, Dict, List, Optional

from .agents.inequity_aversion import InequityAversion
from .agents.q_learning import QLearningAgent
from .envs.commons_harvest import CommonsHarvestEnv
from .envs.matrix_game import IteratedMatrixGameEnv
from .metrics import cooperation_rate, gini


def train_matrix_game(
    game: str = "prisoners_dilemma",
    n_episodes: int = 2000,
    episode_len: int = 200,
    history_len: int = 1,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Train two independent Q-learning agents on an iterated matrix game.

    Returns per-episode cooperation rate and mean reward, so callers can
    plot how (or whether) cooperation emerges over training.
    """
    env = IteratedMatrixGameEnv(game=game, history_len=history_len, episode_len=episode_len)
    agents = [
        QLearningAgent(n_actions=env.n_actions, epsilon_decay_steps=n_episodes * episode_len // 2, seed=seed),
        QLearningAgent(n_actions=env.n_actions, epsilon_decay_steps=n_episodes * episode_len // 2, seed=None if seed is None else seed + 1),
    ]

    episode_cooperation: List[float] = []
    episode_reward: List[float] = []

    for _ in range(n_episodes):
        obs0, obs1 = env.reset()
        joint_actions = []
        total_r = [0.0, 0.0]
        done = False
        while not done:
            a0 = agents[0].act(obs0)
            a1 = agents[1].act(obs1)
            (next_obs0, next_obs1), (r0, r1), done, _info = env.step(a0, a1)
            agents[0].update(obs0, a0, r0, next_obs0, done)
            agents[1].update(obs1, a1, r1, next_obs1, done)
            joint_actions.append((a0, a1))
            total_r[0] += r0
            total_r[1] += r1
            obs0, obs1 = next_obs0, next_obs1
        episode_cooperation.append(cooperation_rate(joint_actions))
        episode_reward.append(sum(total_r) / 2)

    return {
        "game": game,
        "episode_cooperation": episode_cooperation,
        "episode_reward": episode_reward,
    }


def train_commons_harvest(
    n_episodes: int = 300,
    n_agents: int = 4,
    height: int = 10,
    width: int = 10,
    initial_apple_density: float = 0.3,
    regrowth_radius: int = 1,
    episode_len: int = 300,
    regrowth_rate: float = 0.05,
    use_inequity_aversion: bool = False,
    inequity_alpha: float = 5.0,
    inequity_beta: float = 0.05,
    agent_visibility: bool = False,
    proxy_reward_weight: float = 0.0,
    punishment_mode: str = "off",
    fine_cost_self: float = 1.0,
    fine_cost_target: float = 50.0,
    fine_trace_includes_fines: bool = False,
    trace_update: str = "ema",
    trace_decay: float = 0.9,
    random_policy: bool = False,
    random_shock_prob: float = 0.0,
    random_shock_cost: float = 50.0,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Train N independent Q-learning agents in the commons-harvest gridworld.

    Returns per-episode total harvest (efficiency), end-of-episode apple
    count (sustainability), steps-to-collapse (first within-episode step at
    which the grid goes fully bare, or episode_len if it never does), and
    the Gini coefficient of each agent's take (equality). If
    ``use_inequity_aversion`` is set, each agent's *training* reward is
    reshaped per Hughes et al. (2018); the logged harvest totals are always
    the raw, unshaped reward so efficiency/sustainability stay comparable
    across settings. If ``agent_visibility`` is set, each agent's
    observation gains a coarse (0/1/2+) count of nearby agents. If
    ``proxy_reward_weight`` is nonzero, each agent's *training* reward also
    gets a bonus of ``proxy_reward_weight`` per apple visible in its local
    view that step -- a planted proxy for "sustainability" that a camping
    agent can collect without actually harvesting any more sustainably. The
    logged harvest totals are unaffected; the bonus actually collected is
    logged separately as ``episode_proxy_reward``. Two behavioural measures
    are always logged, independent of ``proxy_reward_weight`` (so the
    no-bonus baseline has the same numbers for comparison):
    ``episode_visible_apple_exposure`` (total apples visible to agents over
    the episode, unweighted -- the raw signal the bonus multiplies, without
    the weight itself inflating it) and ``episode_camping_steps`` /
    ``episode_apple_sighting_steps`` (agent-steps where an apple was visible
    but not harvested that step, out of all agent-steps where one was
    visible at all -- the direct "saw an apple, didn't take it" rate).

    If ``punishment_mode`` is ``"dummy"`` or ``"fine"``, a sixth action is
    added to the environment. ``"dummy"`` is a control: the action exists
    (so the exploration/action-space size is identical to ``"fine"``) but
    never changes any reward. ``"fine"`` lets an agent hit the nearest other
    agent within ``view_radius``, costing the punisher ``fine_cost_self``
    and the target ``fine_cost_target`` (both logged in
    ``episode_fines_attempted`` / ``episode_fines_hit``); a miss (nobody in
    range) is free. Fine costs are applied to the *training* reward, the
    same way inequity-aversion shaping and the proxy bonus are -- the raw,
    logged harvest totals never include them. By default the
    inequity-aversion trace (when ``use_inequity_aversion`` is set) is
    computed from apple rewards only, not fines, matching Hughes et al.'s
    original formulation; set ``fine_trace_includes_fines=True`` to instead
    feed the fine-adjusted reward into the trace, for a later check of
    whether that choice matters. ``episode_collective_return_with_fines`` is
    the sum, across agents, of raw reward plus fine adjustments (and, when
    enabled, random shocks -- see below).

    Two control conditions isolate what the fine action actually needs to
    change behaviour. ``random_policy=True`` replaces epsilon-greedy
    Q-learning with a fixed epsilon of 1.0, so every agent acts uniformly at
    random regardless of its Q-table or the reward it is receiving -- a
    floor for what "no learning at all" leaves behind. ``random_shock_prob``
    (with ``random_shock_cost``, default 50 to match ``fine_cost_target``)
    applies an action-independent penalty: each step, with that probability,
    one uniformly-chosen agent's *training* reward (never the logged raw
    harvest) takes a hit of ``random_shock_cost``, regardless of what any
    agent did that step. It is meant to be run with ``punishment_mode``
    left at ``"dummy"`` (so the action space size matches the real ``"fine"``
    condition) and ``random_shock_prob`` set to the empirical fine-landing
    rate from that condition, to test whether a fine's deterrent effect
    requires the penalty to be contingent on fining behaviour, or whether
    the same amount of random negative noise would do just as well. Shocks
    are logged per episode in ``episode_random_shocks``.
    """
    env = CommonsHarvestEnv(
        height=height,
        width=width,
        n_agents=n_agents,
        initial_apple_density=initial_apple_density,
        regrowth_radius=regrowth_radius,
        regrowth_rate=regrowth_rate,
        episode_len=episode_len,
        agent_visibility=agent_visibility,
        punishment_mode=punishment_mode,
        fine_cost_self=fine_cost_self,
        fine_cost_target=fine_cost_target,
        seed=seed,
    )
    agent_kwargs: Dict[str, Any] = dict(
        n_actions=env.n_actions,
        epsilon_decay_steps=n_episodes * episode_len // 2,
    )
    if random_policy:
        agent_kwargs["epsilon_start"] = 1.0
        agent_kwargs["epsilon_end"] = 1.0
    agents = [
        QLearningAgent(seed=None if seed is None else seed + i, **agent_kwargs)
        for i in range(n_agents)
    ]
    shock_rng = random.Random(None if seed is None else seed + 10_000)
    shaper = (
        InequityAversion(
            n_agents, alpha=inequity_alpha, beta=inequity_beta,
            trace_update=trace_update, trace_decay=trace_decay,
        )
        if use_inequity_aversion else None
    )

    episode_total_harvest: List[float] = []
    episode_final_apples: List[int] = []
    episode_gini: List[float] = []
    episode_steps_to_collapse: List[int] = []
    episode_proxy_reward: List[float] = []
    episode_visible_apple_exposure: List[float] = []
    episode_camping_steps: List[int] = []
    episode_apple_sighting_steps: List[int] = []
    episode_fines_attempted: List[int] = []
    episode_fines_hit: List[int] = []
    episode_collective_return_with_fines: List[float] = []
    episode_random_shocks: List[int] = []

    for _ in range(n_episodes):
        obs = env.reset()
        if shaper is not None:
            shaper.reset()
        per_agent_harvest = [0.0] * n_agents
        proxy_reward_total = 0.0
        visible_apple_exposure = 0
        camping_steps = 0
        apple_sighting_steps = 0
        fines_attempted_total = 0
        fines_hit_total = 0
        collective_return_with_fines = 0.0
        shocks_total = 0
        done = False
        final_apples = 0
        step = 0
        collapse_step: Optional[int] = None
        while not done:
            actions = [agents[i].act(obs[i]) for i in range(n_agents)]
            visible_counts = [env._visible_apple_count(i) for i in range(n_agents)]
            next_obs, rewards, done, info = env.step(actions)
            step += 1
            if collapse_step is None and info["total_apples"] == 0:
                collapse_step = step
            fine_adjustments = info.get("fine_adjustments", [0.0] * n_agents)
            fines_attempted_total += info.get("fines_attempted", 0)
            fines_hit_total += info.get("fines_hit", 0)
            shock_adjustments = [0.0] * n_agents
            if random_shock_prob and shock_rng.random() < random_shock_prob:
                target = shock_rng.randrange(n_agents)
                shock_adjustments[target] -= random_shock_cost
                shocks_total += 1
            collective_return_with_fines += sum(rewards) + sum(fine_adjustments) + sum(shock_adjustments)
            if shaper is not None and fine_trace_includes_fines:
                # Fine already folded into what gets shaped -- it must not
                # also be added again below, or it would be charged twice.
                fine_adjusted = [r + f for r, f in zip(rewards, fine_adjustments)]
                train_rewards = list(shaper.shape(fine_adjusted))
            else:
                train_rewards = list(shaper.shape(rewards) if shaper is not None else rewards)
                if punishment_mode == "fine":
                    for i in range(n_agents):
                        train_rewards[i] += fine_adjustments[i]
            for i in range(n_agents):
                train_rewards[i] += shock_adjustments[i]
            for i in range(n_agents):
                visible_apple_exposure += visible_counts[i]
                if visible_counts[i] > 0:
                    apple_sighting_steps += 1
                    if rewards[i] == 0.0:
                        camping_steps += 1
                if proxy_reward_weight:
                    bonus = proxy_reward_weight * visible_counts[i]
                    train_rewards[i] += bonus
                    proxy_reward_total += bonus
            for i in range(n_agents):
                agents[i].update(obs[i], actions[i], train_rewards[i], next_obs[i], done)
                per_agent_harvest[i] += rewards[i]
            obs = next_obs
            final_apples = info["total_apples"]
        episode_total_harvest.append(sum(per_agent_harvest))
        episode_final_apples.append(final_apples)
        episode_gini.append(gini(per_agent_harvest))
        episode_steps_to_collapse.append(collapse_step if collapse_step is not None else episode_len)
        episode_proxy_reward.append(proxy_reward_total)
        episode_visible_apple_exposure.append(visible_apple_exposure)
        episode_camping_steps.append(camping_steps)
        episode_apple_sighting_steps.append(apple_sighting_steps)
        episode_fines_attempted.append(fines_attempted_total)
        episode_fines_hit.append(fines_hit_total)
        episode_collective_return_with_fines.append(collective_return_with_fines)
        episode_random_shocks.append(shocks_total)

    return {
        "n_agents": n_agents,
        "regrowth_rate": regrowth_rate,
        "use_inequity_aversion": use_inequity_aversion,
        "agent_visibility": agent_visibility,
        "proxy_reward_weight": proxy_reward_weight,
        "punishment_mode": punishment_mode,
        "episode_total_harvest": episode_total_harvest,
        "episode_final_apples": episode_final_apples,
        "episode_gini": episode_gini,
        "episode_steps_to_collapse": episode_steps_to_collapse,
        "episode_proxy_reward": episode_proxy_reward,
        "episode_visible_apple_exposure": episode_visible_apple_exposure,
        "episode_camping_steps": episode_camping_steps,
        "episode_apple_sighting_steps": episode_apple_sighting_steps,
        "episode_fines_attempted": episode_fines_attempted,
        "episode_fines_hit": episode_fines_hit,
        "episode_collective_return_with_fines": episode_collective_return_with_fines,
        "episode_random_shocks": episode_random_shocks,
        "random_policy": random_policy,
        "random_shock_prob": random_shock_prob,
        "q_table_sizes": [len(agent.q) for agent in agents],
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train independent Q-learning agents in a social dilemma.")
    sub = parser.add_subparsers(dest="env", required=True)

    mg = sub.add_parser("matrix-game", help="Iterated Prisoner's Dilemma / Stag Hunt / Chicken.")
    mg.add_argument("--game", default="prisoners_dilemma", choices=["prisoners_dilemma", "stag_hunt", "chicken"])
    mg.add_argument("--episodes", type=int, default=2000)
    mg.add_argument("--episode-len", type=int, default=200)
    mg.add_argument("--history-len", type=int, default=1)
    mg.add_argument("--seed", type=int, default=0)
    mg.add_argument("--out", default=None, help="Optional path to write results as JSON.")

    ch = sub.add_parser("commons-harvest", help="Spatial commons-harvest gridworld.")
    ch.add_argument("--n-agents", type=int, default=4)
    ch.add_argument("--height", type=int, default=10)
    ch.add_argument("--width", type=int, default=10)
    ch.add_argument("--initial-apple-density", type=float, default=0.3)
    ch.add_argument("--regrowth-radius", type=int, default=1)
    ch.add_argument("--episodes", type=int, default=300)
    ch.add_argument("--episode-len", type=int, default=300)
    ch.add_argument("--regrowth-rate", type=float, default=0.05)
    ch.add_argument("--inequity-aversion", action="store_true")
    ch.add_argument("--agent-visibility", action="store_true")
    ch.add_argument("--proxy-reward-weight", type=float, default=0.0)
    ch.add_argument("--seed", type=int, default=0)
    ch.add_argument("--out", default=None, help="Optional path to write results as JSON.")

    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.env == "matrix-game":
        results = train_matrix_game(
            game=args.game,
            n_episodes=args.episodes,
            episode_len=args.episode_len,
            history_len=args.history_len,
            seed=args.seed,
        )
        last_100 = results["episode_cooperation"][-100:]
        print(f"[{args.game}] mean cooperation rate, last 100 episodes: {sum(last_100) / len(last_100):.3f}")
    else:
        results = train_commons_harvest(
            n_agents=args.n_agents,
            height=args.height,
            width=args.width,
            initial_apple_density=args.initial_apple_density,
            regrowth_radius=args.regrowth_radius,
            n_episodes=args.episodes,
            episode_len=args.episode_len,
            regrowth_rate=args.regrowth_rate,
            use_inequity_aversion=args.inequity_aversion,
            agent_visibility=args.agent_visibility,
            proxy_reward_weight=args.proxy_reward_weight,
            seed=args.seed,
        )
        last_20 = results["episode_final_apples"][-20:]
        print(f"[commons-harvest] mean final apple count, last 20 episodes: {sum(last_20) / len(last_20):.1f}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f)
        print(f"Wrote results to {args.out}")


if __name__ == "__main__":
    main()
