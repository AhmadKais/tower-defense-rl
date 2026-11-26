# All the numbers of the game in one place, so they are easy to find and change.

START_GOLD = 12
START_LIVES = 10
WAVE_GOLD = 7          # gold after every wave

WALL_COST = 1
TOWER_COST = 4
TOWER_RANGE_SQ = 5     # a tower reaches cells with dr*dr + dc*dc <= 5 (about 2 cells)
TOWER_DAMAGE = 1       # damage per tick, one target per tower

SPAWN_GAP = 2          # ticks between two enemies of a wave
MAX_TICKS = 5000       # safety limit for one wave

KILL_REWARD = 1.0
LIFE_PENALTY = 2.0     # for every life lost
