# "What the agent thinks": on every cell, how much the agent wants to build there.
# Blue = a tower, orange = a wall, brighter = it likes it more.
# The number is how much it likes the cell (100 = its favourite move).
# The yellow ring is the move it will make. Press T in the window to turn it off.

import math

import pygame

from td.decor import center
from td.sprites import CELL


def draw_overlay(board, env, scores, font):
    n = env.n_cells
    shade = pygame.Surface((CELL, CELL), pygame.SRCALPHA)
    best = None
    for action in env.legal_actions():
        if best is None or scores[action] > scores[best]:
            best = action
    for r in range(env.height):
        for c in range(env.width):
            index = r * env.width + c
            tower = scores[n + index]
            wall = scores[index]
            if tower < 0.02 and wall < 0.02:
                continue
            shade.fill((0, 0, 0, 0))
            # the square root makes weak second choices still visible
            if tower >= wall:
                shade.fill((70, 140, 255, int(40 + 150 * math.sqrt(tower))))
            else:
                shade.fill((255, 150, 50, int(40 + 150 * math.sqrt(wall))))
            board.blit(shade, (c * CELL, r * CELL))
            percent = font.render(f"{int(100 * max(tower, wall))}", True, (255, 255, 255))
            board.blit(percent, (c * CELL + 3, r * CELL + 2))
    if best is None:
        return
    start = int(100 * scores[env.start_action])
    text = f"start the wave: {start}"
    if best == env.start_action:
        text = "next: START THE WAVE"
    label = font.render(text, True, (255, 230, 90))
    board.blit(label, (8, board.get_height() - 24))
    if best == env.start_action:
        return
    index = best % n
    cell = (index // env.width, index % env.width)
    pygame.draw.circle(board, (255, 230, 90), center(cell), CELL // 2 - 2, 3)
