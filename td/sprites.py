# The pictures of the game, drawn with plain pygame shapes (no image files).
# Every function gets the screen and the pixel position to draw at.

import math

import pygame

CELL = 56

GRASS = (58, 110, 64)
GRASS_DARK = (50, 98, 56)
ROAD = (150, 120, 82)
ROAD_EDGE = (118, 92, 62)
ENEMY_COLORS = {"runner": (245, 205, 60), "soldier": (235, 120, 50), "tank": (150, 80, 190)}


def draw_rock(screen, x, y):
    points = [(x + 10, y + 42), (x + 6, y + 26), (x + 16, y + 12), (x + 34, y + 8),
              (x + 48, y + 20), (x + 50, y + 40), (x + 36, y + 48)]
    pygame.draw.polygon(screen, (96, 98, 104), points)
    pygame.draw.polygon(screen, (125, 128, 134), points[1:5])
    pygame.draw.polygon(screen, (60, 62, 68), points, 2)


def draw_wall(screen, x, y):
    pygame.draw.rect(screen, (120, 72, 44), (x + 3, y + 3, CELL - 6, CELL - 6), border_radius=4)
    brick = (182, 104, 62)
    height = (CELL - 10) // 4
    for row in range(4):
        top = y + 5 + row * height
        shift = 0
        if row % 2 == 1:
            shift = 12
        left = x + 5 - shift
        while left < x + CELL - 5:
            start = max(left, x + 5)
            end = min(left + 22, x + CELL - 5)
            if end - start > 3:
                pygame.draw.rect(screen, brick, (start, top, end - start - 2, height - 2))
            left += 24


def draw_tower(screen, center, angle, firing):
    x, y = center
    pygame.draw.circle(screen, (40, 44, 52), (x + 2, y + 4), 22)  # shadow
    pygame.draw.rect(screen, (110, 116, 128), (x - 21, y - 21, 42, 42), border_radius=8)
    pygame.draw.rect(screen, (70, 76, 88), (x - 21, y - 21, 42, 42), 2, border_radius=8)
    pygame.draw.circle(screen, (60, 110, 210), (x, y), 14)
    pygame.draw.circle(screen, (120, 170, 255), (x - 4, y - 4), 6)
    end_x = x + math.cos(angle) * 22
    end_y = y + math.sin(angle) * 22
    pygame.draw.line(screen, (30, 40, 70), (x, y), (end_x, end_y), 7)
    if firing:
        pygame.draw.circle(screen, (255, 240, 150), (int(end_x), int(end_y)), 6)


def draw_portal(screen, center, frame):
    x, y = center
    for i in range(4):
        radius = 24 - i * 6 + int(2 * math.sin(frame * 0.15 + i))
        color = (90 + i * 30, 40 + i * 20, 160 + i * 20)
        pygame.draw.circle(screen, color, (x, y), max(radius, 3))
    pygame.draw.circle(screen, (230, 210, 255), (x, y), 4)


def draw_castle(screen, center, frame, hurt):
    x, y = center
    stone = (190, 190, 200)
    if hurt:
        stone = (240, 110, 110)
    pygame.draw.rect(screen, stone, (x - 24, y - 12, 48, 34))
    for i in range(4):
        pygame.draw.rect(screen, stone, (x - 24 + i * 13, y - 21, 10, 10))
    pygame.draw.rect(screen, (90, 90, 100), (x - 24, y - 12, 48, 34), 2)
    pygame.draw.rect(screen, (70, 50, 40), (x - 7, y + 4, 14, 18), border_top_left_radius=7,
                     border_top_right_radius=7)
    pygame.draw.line(screen, (60, 60, 60), (x, y - 21), (x, y - 36), 2)
    wave = int(3 * math.sin(frame * 0.2))
    pygame.draw.polygon(screen, (220, 50, 50), [(x, y - 36), (x + 15, y - 32 + wave), (x, y - 28)])


def draw_enemy(screen, kind, center, scale=1.0):
    x, y = center
    color = ENEMY_COLORS[kind]
    dark = (color[0] // 2, color[1] // 2, color[2] // 2)
    if kind == "tank":
        size = int(15 * scale)
        pygame.draw.rect(screen, (50, 50, 55), (x - size - 2, y - size, 2 * size + 4, 2 * size),
                         border_radius=4)
        pygame.draw.rect(screen, color, (x - size + 2, y - size + 4, 2 * size - 4, 2 * size - 8),
                         border_radius=4)
        pygame.draw.circle(screen, dark, (x, y), int(7 * scale))
        pygame.draw.line(screen, dark, (x, y), (x + int(12 * scale), y), int(4 * scale))
        return
    size = int(13 * scale)
    if kind == "runner":
        size = int(9 * scale)
    pygame.draw.circle(screen, dark, (x, y + 2), size)
    pygame.draw.circle(screen, color, (x, y), size)
    if kind == "soldier":
        helmet = pygame.Rect(x - size, y - size, 2 * size, 2 * size)
        pygame.draw.arc(screen, dark, helmet, 0.3, 2.85, max(2, int(5 * scale)))
    eye = max(2, int(3 * scale))
    pygame.draw.circle(screen, (255, 255, 255), (x - size // 3, y - 1), eye)
    pygame.draw.circle(screen, (255, 255, 255), (x + size // 3, y - 1), eye)
    pygame.draw.circle(screen, (20, 20, 20), (x - size // 3 + 1, y - 1), max(1, eye // 2))
    pygame.draw.circle(screen, (20, 20, 20), (x + size // 3 + 1, y - 1), max(1, eye // 2))


def draw_health(screen, center, hp, max_hp):
    x, y = center
    share = max(hp, 0) / max_hp
    color = (70, 220, 90)
    if share < 0.6:
        color = (240, 200, 60)
    if share < 0.3:
        color = (230, 60, 60)
    pygame.draw.rect(screen, (30, 30, 30), (x - 16, y - 26, 32, 6))
    pygame.draw.rect(screen, color, (x - 15, y - 25, int(30 * share), 4))


def draw_heart(screen, x, y, filled):
    color = (225, 60, 75)
    if not filled:
        color = (80, 80, 90)
    pygame.draw.circle(screen, color, (x + 4, y + 4), 4)
    pygame.draw.circle(screen, color, (x + 11, y + 4), 4)
    pygame.draw.polygon(screen, color, [(x, y + 5), (x + 15, y + 5), (x + 7, y + 14)])


def draw_coin(screen, x, y):
    pygame.draw.circle(screen, (180, 130, 20), (x + 8, y + 8), 9)
    pygame.draw.circle(screen, (250, 205, 60), (x + 8, y + 8), 7)
    pygame.draw.line(screen, (180, 130, 20), (x + 8, y + 4), (x + 8, y + 12), 2)
