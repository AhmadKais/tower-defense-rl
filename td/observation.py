# What the neural network agents see: a stack of grids the size of the map.
# The first grids describe the board, the last ones are numbers (gold, wave, ...)
# copied into every cell, so a convolution can use them anywhere.

import numpy as np

from td import rules
from td.coverage import coverage_grid
from td.enemies import HP_GROWTH, RANDOM_WAVE_STRENGTH, TYPE_NAMES, WAVES
from td.enemies import threat, wave_mix, wave_threat

CHANNEL_NAMES = [
    "rocks", "walls", "towers", "spawn", "base", "path", "coverage", "distance",
    "gold", "wave", "lives", "runners", "soldiers", "tanks",
]
N_CHANNELS = len(CHANNEL_NAMES)


def make_observation(env):
    height = env.height
    width = env.width
    obs = np.zeros((N_CHANNELS, height, width), dtype=np.float32)
    obs[0] = env.rocks
    obs[1] = env.walls
    obs[2] = env.tower_grid
    obs[3][env.spawn] = 1.0
    obs[4][env.base] = 1.0
    for cell in env.path:
        obs[5][cell] = 1.0
    obs[6] = np.minimum(coverage_grid(env.towers, height, width) / 4.0, 1.0)
    reachable = env.dist >= 0
    obs[7][reachable] = env.dist[reachable] / float(height * width)

    obs[8] = min(env.gold / 20.0, 1.0)
    obs[9] = env.wave / float(len(env.waves))
    obs[10] = env.lives / float(rules.START_LIVES)
    mix = wave_mix(env.waves, env.wave)
    for i in range(len(TYPE_NAMES)):
        obs[11 + i] = mix[TYPE_NAMES[i]] / 10.0
    return obs


def future_threat(env):
    # 3 extra grids, one per enemy type: how dangerous all the waves that are still
    # to come are (with the extra health of later waves). Only used with see_waves,
    # so the agent can get ready for the waves after the next one.
    total = 0.0
    for wave in WAVES:
        total += wave_threat(wave)
    total = total * RANDOM_WAVE_STRENGTH
    grids = np.zeros((len(TYPE_NAMES), env.height, env.width), dtype=np.float32)
    for index in range(env.wave, len(env.waves)):
        growth = 1 + HP_GROWTH * index
        for kind, count in env.waves[index]:
            i = TYPE_NAMES.index(kind)
            grids[i] += threat(kind) * count * growth / total
    return grids
