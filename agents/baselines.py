# Agents that don't learn, to compare the learning agents with.
#
# RandomAgent: any legal action.
# GreedyAgent: a hand written strategy. It looks one placement ahead and picks the
#   one that adds the most "exposure" per gold (how many tower shots an enemy
#   gets on its way). It starts the wave when nothing it can buy helps any more.

import random

from agents.effects import placement_effects
from td import rules
from td.legal import TOWER


class RandomAgent:
    def act(self, env, obs=None, greedy=False):
        return random.choice(env.legal_actions())


class GreedyAgent:
    def act(self, env, obs=None, greedy=False):
        best_action = env.start_action
        best_gain = 0.0
        for effect in placement_effects(env):
            cost = rules.WALL_COST
            if effect.kind == TOWER:
                cost = rules.TOWER_COST
            gain = effect.exposure_gain / cost
            if gain > best_gain:
                best_gain = gain
                best_action = effect.action
        return best_action
