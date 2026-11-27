# Tower defense game with a gym-like interface: reset() and step(action).
#
# Between waves the agent spends gold, one action at a time:
#   - place a wall on a cell (changes the route of the enemies)
#   - place a tower on a cell (blocks the cell too, and shoots enemies nearby)
#   - start the next wave
# Enemies walk the shortest path from the spawn to the base, so a placement that
# would cut them off completely is not allowed.
#
# Actions are numbers: wall on cell i = i, tower on cell i = n_cells + i,
# start the wave = 2 * n_cells.

import random

import numpy as np

from td import rules
from td.enemies import WAVES, make_random_waves
from td.legal import START, TOWER, WALL, is_free, legal_mask, path_if_blocked
from td.maps import load_map
from td.observation import N_CHANNELS, make_observation
from td.paths import distance_field, shortest_path
from td.wave import simulate_wave


class TowerDefenseEnv:
    def __init__(self, map_name="open", seed=None, hidden_channels=None, random_waves=False):
        self.map_name = map_name
        self.random_waves = random_waves  # a new mix of enemies every game
        self.hidden_channels = []
        if hidden_channels is not None:
            self.hidden_channels = list(hidden_channels)
        self.rng = random.Random(seed)
        self.rocks, self.spawn, self.base = load_map(map_name, self.rng)
        self.height, self.width = self.rocks.shape
        self.n_cells = self.height * self.width
        self.n_actions = 2 * self.n_cells + 1
        self.start_action = 2 * self.n_cells
        self.n_channels = N_CHANNELS
        self.on_tick = None  # set by the game window to draw the waves
        self.version = 0     # goes up on every change, so agents can cache per state
        self.reset()

    def reset(self):
        if self.map_name == "random":
            self.rocks, self.spawn, self.base = load_map("random", self.rng)
        self.waves = WAVES
        if self.random_waves:
            self.waves = make_random_waves(self.rng)
        self.walls = np.zeros((self.height, self.width), dtype=bool)
        self.tower_grid = np.zeros((self.height, self.width), dtype=bool)
        self.towers = []
        self.gold = rules.START_GOLD
        self.lives = rules.START_LIVES
        self.wave = 0
        self.kills = 0
        self.score = 0.0
        self.done = False
        self.won = False
        self.update_path()
        return self.get_observation()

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

    def step(self, action):
        if self.done:
            raise RuntimeError("the game is over, call reset() first")
        if not self.legal_mask()[action]:
            raise ValueError("illegal action " + str(action))
        kind, cell = self.decode(action)
        if kind == START:
            return self.run_wave()
        if kind == WALL:
            self.walls[cell] = True
            self.gold -= rules.WALL_COST
        else:
            self.tower_grid[cell] = True
            self.towers.append(cell)
            self.gold -= rules.TOWER_COST
        self.update_path()
        return self.get_observation(), 0.0, False, self.info()

    def run_wave(self):
        kills, lives_lost = simulate_wave(self, self.on_tick)
        self.kills += kills
        self.lives = max(0, self.lives - lives_lost)
        self.wave += 1
        self.gold += rules.WAVE_GOLD
        self.mask = None
        self.version += 1
        reward = kills * rules.KILL_REWARD - lives_lost * rules.LIFE_PENALTY
        self.score += reward
        if self.lives == 0:
            self.done = True
        elif self.wave == len(self.waves):
            self.done = True
            self.won = True
        info = self.info()
        info["wave kills"] = kills
        info["wave lives lost"] = lives_lost
        return self.get_observation(), reward, self.done, info

    def info(self):
        return {"wave": self.wave, "lives": self.lives, "gold": self.gold,
                "kills": self.kills, "won": self.won, "score": self.score}

    def get_observation(self):
        obs = make_observation(self)
        for channel in self.hidden_channels:  # for the ablation experiments
            obs[channel] = 0.0
        return obs
