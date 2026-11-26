# Agents that don't learn, to compare the learning agents with.
#
# RandomAgent: any legal action.
# GreedyAgent: a hand written strategy. It looks one placement ahead and picks the
#   one that adds the most "exposure" per gold (how many tower shots an enemy
#   gets on its way). It starts the wave when nothing it can buy helps any more.

import random

from td.coverage import coverage_grid, exposure, tower_area
from td.env import TOWER, WALL


class RandomAgent:
    def act(self, env, obs=None, greedy=False):
        return random.choice(env.legal_actions())


class GreedyAgent:
    def act(self, env, obs=None, greedy=False):
        grid = coverage_grid(env.towers, env.height, env.width)
        now = exposure(env.path, grid)
        on_path = set(env.path)
        best_action = env.start_action
        best_gain = 0.0
        for action in env.legal_actions():
            kind, cell = env.decode(action)
            if kind != WALL and kind != TOWER:
                continue
            path = env.path
            if cell in on_path:
                path = env.path_if_blocked(cell)
            if kind == TOWER:
                new_grid = grid.copy()
                for covered in tower_area(cell, env.height, env.width):
                    new_grid[covered] += 1
                gain = (exposure(path, new_grid) - now) / 4.0  # a tower costs 4 walls
            else:
                gain = exposure(path, grid) - now
            if gain > best_gain:
                best_gain = gain
                best_action = action
        return best_action
