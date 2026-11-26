# What each possible placement would change, worked out without changing the game.
# Used by the greedy baseline and by the features of approximate Q-learning.

from td.coverage import coverage_grid, exposure, tower_area
from td.legal import TOWER, WALL


class Effect:
    def __init__(self, action, kind, cell, path, path_gain, exposure_gain, cell_coverage):
        self.action = action
        self.kind = kind
        self.cell = cell
        self.path = path                    # the enemy route after this placement
        self.path_gain = path_gain                 # how many cells longer the route gets
        self.exposure_gain = float(exposure_gain)  # how many more tower shots per enemy
        self.cell_coverage = float(cell_coverage)  # towers that reach this cell already


def placement_effects(env):
    # returns one Effect for every legal wall or tower placement
    grid = coverage_grid(env.towers, env.height, env.width)
    now = exposure(env.path, grid)
    on_path = set(env.path)
    effects = []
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
            gain = exposure(path, new_grid) - now
        else:
            gain = exposure(path, grid) - now
        effects.append(Effect(action, kind, cell, path, len(path) - len(env.path),
                              gain, grid[cell]))
    return effects
