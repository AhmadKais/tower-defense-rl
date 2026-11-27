# The board part of the game: what is blocked, the path of the enemies, the action
# numbers and which actions are legal. The environment in env.py builds on this.
#
# Actions are numbers: wall on cell i = i, tower on cell i = n_cells + i,
# start the wave = 2 * n_cells.

import numpy as np

from td.legal import START, is_free, legal_mask, path_if_blocked
from td.paths import distance_field, shortest_path


class Grid:
    def blocked(self):
        return self.rocks | self.walls | self.tower_grid

    def update_path(self):
        self.dist = distance_field(self.blocked(), self.base)
        self.path = shortest_path(self.dist, self.spawn)
        self.mask = None  # the legal moves have to be worked out again
        self.version += 1

    def encode(self, kind, cell):
        if kind == START:
            return self.start_action
        return kind * self.n_cells + cell[0] * self.width + cell[1]

    def decode(self, action):
        if action == self.start_action:
            return START, None
        kind = action // self.n_cells
        index = action % self.n_cells
        return kind, (index // self.width, index % self.width)

    def is_free(self, cell):
        return is_free(self, cell)

    def path_if_blocked(self, cell):
        return path_if_blocked(self, cell)

    def legal_mask(self):
        if self.mask is None:  # worked out once per state
            self.mask = legal_mask(self)
        return self.mask

    def legal_actions(self):
        actions = []
        for action in np.flatnonzero(self.legal_mask()):
            actions.append(int(action))
        return actions
