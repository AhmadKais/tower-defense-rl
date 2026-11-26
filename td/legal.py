# Which actions are allowed right now.
# A cell can be built on if it is empty (no rock, wall, tower, spawn or base),
# the player has the gold, and the enemies can still reach the base afterwards.

import numpy as np

from td import rules
from td.paths import distance_field, shortest_path

WALL = 0
TOWER = 1
START = 2


def is_free(env, cell):
    if env.rocks[cell] or env.walls[cell] or env.tower_grid[cell]:
        return False
    return cell != env.spawn and cell != env.base


def path_if_blocked(env, cell):
    # the route the enemies would take with this cell blocked (None = cut off)
    blocked = env.blocked()
    blocked[cell] = True
    return shortest_path(distance_field(blocked, env.base), env.spawn)


def legal_mask(env):
    mask = np.zeros(env.n_actions, dtype=bool)
    mask[env.start_action] = True
    on_path = set(env.path)
    for r in range(env.height):
        for c in range(env.width):
            cell = (r, c)
            if not is_free(env, cell):
                continue
            # blocking a cell off the current path always leaves that path open
            if cell in on_path and path_if_blocked(env, cell) is None:
                continue
            if env.gold >= rules.WALL_COST:
                mask[env.encode(WALL, cell)] = True
            if env.gold >= rules.TOWER_COST:
                mask[env.encode(TOWER, cell)] = True
    return mask
