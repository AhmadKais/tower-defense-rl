# Tower defense game with a gym-like interface: reset() and step(action).
#
# Between waves the agent spends gold, one action at a time:
#   - place a wall on a cell (changes the route of the enemies)
#   - place a tower on a cell (blocks the cell too, and shoots enemies nearby)
#   - start the next wave
# Enemies walk the shortest path from the spawn to the base, so a placement that
# would cut them off completely is not allowed.
#
# The board, the path and the action numbers are in grid.py.

import random

import numpy as np

from td import rules
from td.enemies import TYPE_NAMES, WAVES, make_random_waves
from td.grid import Grid
from td.legal import START, WALL
from td.maps import load_map
from td.observation import N_CHANNELS, future_threat, make_observation
from td.wave import simulate_wave


class TowerDefenseEnv(Grid):
    def __init__(self, map_name="open", seed=None, hidden_channels=None, random_waves=False,
                 see_waves=False):
        self.map_name = map_name
        self.random_waves = random_waves  # a new mix of enemies every game
        self.see_waves = see_waves        # 3 more grids: the danger of all waves to come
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
        if see_waves:
            self.n_channels = N_CHANNELS + len(TYPE_NAMES)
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
        if self.see_waves:
            obs = np.concatenate([obs, future_threat(self)])
        return obs
