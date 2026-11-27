# The ground: grass with flowers and bushes (drawn once), the road the enemies walk
# on, the rocks, walls, portal and castle, and a dark edge around the board that
# makes the middle look lit.

import random

import pygame

from td.coverage import tower_area
from td.sprites import (CELL, GRASS, GRASS_DARK, ROAD, ROAD_EDGE, draw_castle, draw_portal,
                        draw_rock, draw_wall)

FLOWERS = [(245, 230, 120), (240, 150, 190), (235, 235, 245), (170, 150, 240)]


def center(cell):
    return (cell[1] * CELL + CELL // 2, cell[0] * CELL + CELL // 2)


def make_grass(height, width):
    surface = pygame.Surface((width * CELL, height * CELL))
    rng = random.Random(3)
    for r in range(height):
        for c in range(width):
            color = GRASS
            if (r + c) % 2 == 1:
                color = GRASS_DARK
            pygame.draw.rect(surface, color, (c * CELL, r * CELL, CELL, CELL))
    for i in range(width * height * 4):
        x = rng.randrange(width * CELL)
        y = rng.randrange(height * CELL)
        pygame.draw.line(surface, (80, 140, 80), (x, y), (x + 2, y - 5), 1)
    for i in range(width * height // 8):
        x = rng.randrange(width * CELL)
        y = rng.randrange(height * CELL)
        for j in range(3):
            spot = (x + rng.randrange(-8, 9), y + rng.randrange(-5, 6))
            pygame.draw.circle(surface, (40, 85, 45), spot, 7)
            pygame.draw.circle(surface, (70, 125, 70), (spot[0] - 2, spot[1] - 2), 4)
    for i in range(width * height // 2):
        x = rng.randrange(width * CELL)
        y = rng.randrange(height * CELL)
        pygame.draw.circle(surface, FLOWERS[rng.randrange(len(FLOWERS))], (x, y), 2)
    return surface


def make_vignette(height, width):
    board_width = width * CELL
    board_height = height * CELL
    surface = pygame.Surface((board_width, board_height), pygame.SRCALPHA)
    bands = 30
    for i in range(bands):
        alpha = int(5 * (bands - i) / bands * 4)
        rect = (i * 2, i * 2, board_width - 4 * i, board_height - 4 * i)
        pygame.draw.rect(surface, (0, 0, 0, alpha), rect, 2)
    return surface


def draw_road(screen, path):
    for color, width in [(ROAD_EDGE, 38), (ROAD, 30)]:
        for i in range(len(path)):
            pygame.draw.circle(screen, color, center(path[i]), width // 2)
            if i > 0:
                pygame.draw.line(screen, color, center(path[i - 1]), center(path[i]), width)
    for cell in path:
        # the same pebbles on a cell every frame
        rng = random.Random(cell[0] * 100 + cell[1])
        x, y = center(cell)
        for i in range(3):
            spot = (x + rng.randrange(-11, 12), y + rng.randrange(-11, 12))
            pygame.draw.circle(screen, (125, 100, 70), spot, rng.randrange(2, 4))


def draw_ground(board, env, grass, frame, hurt, hover):
    # everything under the towers and the enemies
    board.blit(grass, (0, 0))
    draw_road(board, env.path)
    for r in range(env.height):
        for c in range(env.width):
            if env.rocks[r, c]:
                draw_rock(board, c * CELL, r * CELL)
            elif env.walls[r, c]:
                draw_wall(board, c * CELL, r * CELL)
    draw_portal(board, center(env.spawn), frame)
    draw_castle(board, center(env.base), frame, hurt)
    if hover is not None:
        glow = pygame.Surface((CELL, CELL), pygame.SRCALPHA)
        glow.fill((90, 150, 255, 70))
        for cell in tower_area(hover, env.height, env.width):
            board.blit(glow, (cell[1] * CELL, cell[0] * CELL))
