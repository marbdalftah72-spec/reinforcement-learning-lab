"""Evaluation, agent comparison and value-iteration reference solver."""
from __future__ import annotations

from typing import Callable, Dict, List

from .metrics import EpisodeResult, summarise_episodes
from .validation import ensure_gamma, ensure_int


def evaluate_agent(env_factory: Callable, agent, episodes: int = 50, seed=None) -> Dict:
    """Run greedy episodes on fresh environments from ``env_factory``."""
    ensure_int(episodes, "episodes", minimum=1)
    results = []
    for episode in range(episodes):
        env = env_factory()
        state = env.reset(seed=(seed + episode) if seed is not None else None)
        total, length, success = 0.0, 0, False
        while True:
            action = agent.act(state, explore=False)
            state, reward, done, info = env.step(action)
            total += reward
            length += 1
            success = bool(info.get("reached_goal") or info.get("delivered") or success)
            if done:
                break
        results.append(EpisodeResult(episode, total, length, success))
    summary = summarise_episodes(results, tail=min(50, episodes))
    summary["rewards"] = [r.total_reward for r in results]
    return summary


def compare_agents(env_factory: Callable, agents: Dict[str, object],
                   episodes: int = 50, seed: int = 0) -> List[Dict]:
    """Evaluate several agents and return rows sorted best-first."""
    rows = []
    for name, agent in agents.items():
        summary = evaluate_agent(env_factory, agent, episodes=episodes, seed=seed)
        rows.append({
            "agent": name,
            "mean_reward": summary["mean_reward"],
            "success_rate": summary["success_rate"],
            "mean_length": summary["mean_length"],
            "max_reward": summary["max_reward"],
        })
    rows.sort(key=lambda row: row["mean_reward"], reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    return rows


def value_iteration_gridworld(env, gamma: float = 0.99, theta: float = 1e-6,
                              max_iterations: int = 10000) -> Dict:
    """Exact dynamic-programming solution for a deterministic GridWorld.

    This gives experiments a ground-truth optimum to compare learned
    policies against — the lab's built-in sanity oracle.
    """
    gamma = ensure_gamma(gamma)
    ensure_int(max_iterations, "max_iterations", minimum=1)
    cells = [
        (x, y)
        for x in range(env.width)
        for y in range(env.height)
        if (x, y) not in env.walls
    ]
    values = {cell: 0.0 for cell in cells}
    deltas = {0: (0, -1), 1: (1, 0), 2: (0, 1), 3: (-1, 0)}

    def transition(cell, action):
        dx, dy = deltas[action]
        candidate = (cell[0] + dx, cell[1] + dy)
        if not (0 <= candidate[0] < env.width and 0 <= candidate[1] < env.height) \
                or candidate in env.walls:
            return cell, env.wall_reward
        if candidate == env.goal:
            return candidate, env.goal_reward
        return candidate, env.step_reward

    iterations = 0
    for iterations in range(1, max_iterations + 1):
        delta = 0.0
        for cell in cells:
            if cell == env.goal:
                continue
            best = max(
                reward + (0.0 if nxt == env.goal else gamma * values[nxt])
                for nxt, reward in (transition(cell, a) for a in range(4))
            )
            delta = max(delta, abs(best - values[cell]))
            values[cell] = best
        if delta < theta:
            break

    policy = {}
    for cell in cells:
        if cell == env.goal:
            continue
        scores = []
        for action in range(4):
            nxt, reward = transition(cell, action)
            scores.append(reward + (0.0 if nxt == env.goal else gamma * values[nxt]))
        policy[cell] = max(range(4), key=lambda a: scores[a])

    return {
        "values": values,
        "policy": policy,
        "iterations": iterations,
        "start_value": values[env.start],
        "optimal_first_action": policy[env.start],
    }


def policy_agreement(agent, reference_policy: Dict) -> float:
    """Fraction of reference states where the agent picks the same action."""
    if not reference_policy:
        return 0.0
    matches = sum(
        1 for state, action in reference_policy.items()
        if agent.greedy_action(state) == action
    )
    return matches / len(reference_policy)
