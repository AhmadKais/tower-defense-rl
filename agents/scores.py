# How much an agent likes every action. Used to show "what the agent thinks" on the
# board, for the hints in human_play.py and by the planner to pick what to try.
#   PPO: the probability of each action
#   DQN and approximate Q-learning: the Q-value of each action
#   greedy: how much path a tower covers per gold

import numpy as np
import torch

from agents.effects import placement_effects
from td import rules
from td.legal import TOWER


def raw_scores(agent, kind, env, obs):
    # one number per action, bigger = the agent likes it more
    if kind == "ppo":
        with torch.no_grad():
            dist, value = agent.policy(obs, env.legal_mask())
        return dist.probs[0].cpu().numpy()
    if kind == "dqn":
        return agent.q_values(obs)
    scores = np.zeros(env.n_actions)
    if kind == "approxq":
        features = agent.features(env)
        for action in features:
            scores[action] = agent.q_value(features[action])
    if kind == "greedy":
        for effect in placement_effects(env):
            cost = rules.WALL_COST
            if effect.kind == TOWER:
                cost = rules.TOWER_COST
            scores[effect.action] = effect.exposure_gain / cost
    return scores


def action_scores(agent, kind, env, obs, shown=10):
    # the same, scaled for drawing: the best action gets 1, and only the best
    # `shown` actions get more than 0 (otherwise the whole board lights up)
    raw = raw_scores(agent, kind, env, obs)
    legal = env.legal_actions()
    top = best_actions(raw, legal, shown + 1)
    high = raw[top[0]]
    low = raw[top[len(top) - 1]]
    scores = np.zeros(env.n_actions)
    if high > low:
        for action in top:
            scores[action] = (raw[action] - low) / (high - low)
    return scores


def best_actions(scores, legal, how_many):
    # the legal actions with the highest scores, best first
    chosen = []
    while len(chosen) < how_many and len(chosen) < len(legal):
        best = None
        for action in legal:
            if action in chosen:
                continue
            if best is None or scores[action] > scores[best]:
                best = action
        chosen.append(best)
    return chosen


def agent_thoughts(agent, kind, env, obs):
    # the scores to draw on the board, or None for an agent that has no opinion
    if kind == "random":
        return None
    if kind == "planner":
        return action_scores(agent.base, agent.base_kind, env, obs)
    return action_scores(agent, kind, env, obs)
