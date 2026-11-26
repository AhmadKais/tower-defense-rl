# Which cells a tower can shoot at.

import numpy as np

from td.rules import TOWER_RANGE_SQ


def in_range(tower, cell):
    dr = tower[0] - cell[0]
    dc = tower[1] - cell[1]
    return dr * dr + dc * dc <= TOWER_RANGE_SQ


def tower_area(tower, height, width):
    # all the cells this tower reaches
    cells = []
    for r in range(height):
        for c in range(width):
            if in_range(tower, (r, c)):
                cells.append((r, c))
    return cells


def coverage_grid(towers, height, width):
    # for every cell, how many towers can shoot at it
    grid = np.zeros((height, width), dtype=np.float32)
    for tower in towers:
        for cell in tower_area(tower, height, width):
            grid[cell] += 1
    return grid


def exposure(path, grid):
    # how many tower shots an enemy walking the path can get, for one tick per cell.
    # Slower enemies stay longer on each cell, so they get delay times this.
    if path is None:
        return 0.0
    total = 0.0
    for cell in path:
        total += grid[cell]
    return total
