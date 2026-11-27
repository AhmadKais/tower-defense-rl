# Shortest paths on the grid with breadth-first search.
# Enemies always walk the shortest path from the spawn to the base.

from collections import deque

import numpy as np

MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right


def distance_field(blocked, target):
    # number of steps from every cell to the target, -1 where it can't be reached
    height, width = blocked.shape
    walls = blocked.tolist()  # plain lists are much faster than numpy for single cells
    dist = []
    for r in range(height):
        row = []
        for c in range(width):
            row.append(-1)
        dist.append(row)
    dist[target[0]][target[1]] = 0
    queue = deque([target])
    while len(queue) > 0:
        r, c = queue.popleft()
        for dr, dc in MOVES:
            nr = r + dr
            nc = c + dc
            if nr < 0 or nr >= height or nc < 0 or nc >= width:
                continue
            if walls[nr][nc] or dist[nr][nc] != -1:
                continue
            dist[nr][nc] = dist[r][c] + 1
            queue.append((nr, nc))
    return np.array(dist, dtype=np.int32)


def shortest_path(dist, start):
    # follows the distances down to 0; returns the cells from start to target,
    # or None if the target can't be reached. Ties go to the first move in MOVES,
    # so the path is always the same for the same layout.
    if dist[start] == -1:
        return None
    height, width = dist.shape
    path = [start]
    cell = start
    while dist[cell] > 0:
        for dr, dc in MOVES:
            nr = cell[0] + dr
            nc = cell[1] + dc
            if 0 <= nr < height and 0 <= nc < width and dist[nr, nc] == dist[cell] - 1:
                cell = (nr, nc)
                break
        path.append(cell)
    return path
