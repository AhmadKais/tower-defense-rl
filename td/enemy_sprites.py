# The enemies: a runner (small, with legs), a soldier (with a helmet) and a tank.
# frame makes them move (legs, bobbing, tank tracks), facing is the direction they walk,
# so their eyes look that way.

import math

import pygame

ENEMY_COLORS = {"runner": (245, 205, 60), "soldier": (235, 120, 50), "tank": (150, 80, 190)}
SHADOW = (40, 60, 40)


def darker(color):
    return (color[0] // 2, color[1] // 2, color[2] // 2)


def draw_eyes(screen, x, y, size, facing):
    eye = max(2, size // 4)
    look_x = int(facing[0] * eye * 0.6)
    look_y = int(facing[1] * eye * 0.6)
    for side in [-1, 1]:
        eye_x = x + side * size // 3
        pygame.draw.circle(screen, (255, 255, 255), (eye_x, y - 1), eye)
        pygame.draw.circle(screen, (20, 20, 20), (eye_x + look_x, y - 1 + look_y),
                           max(1, eye // 2))


def draw_tank(screen, x, y, scale, frame, facing):
    color = ENEMY_COLORS["tank"]
    size = int(15 * scale)
    pygame.draw.ellipse(screen, SHADOW, (x - size, y + size - 6, 2 * size + 4, 10))
    for side in [-1, 1]:
        # the tracks, with stripes that move while it drives
        track_y = y + size - 7
        if side < 0:
            track_y = y - size
        pygame.draw.rect(screen, (45, 45, 50), (x - size - 2, track_y, 2 * size + 4, 7),
                         border_radius=3)
        offset = frame % 6
        stripe = x - size + offset
        while stripe < x + size:
            pygame.draw.line(screen, (90, 90, 95), (stripe, track_y + 1), (stripe, track_y + 5))
            stripe += 6
    pygame.draw.rect(screen, color, (x - size + 2, y - size + 6, 2 * size - 4, 2 * size - 12),
                     border_radius=4)
    pygame.draw.circle(screen, darker(color), (x, y), int(7 * scale))
    gun_x = x + int(facing[0] * 14 * scale)
    gun_y = y + int(facing[1] * 14 * scale)
    pygame.draw.line(screen, darker(color), (x, y), (gun_x, gun_y), max(2, int(4 * scale)))


def draw_enemy(screen, kind, center, scale=1.0, frame=0, facing=(1, 0)):
    x, y = center
    if kind == "tank":
        draw_tank(screen, x, y, scale, frame, facing)
        return
    color = ENEMY_COLORS[kind]
    size = int(13 * scale)
    speed = 0.3
    if kind == "runner":
        size = int(9 * scale)
        speed = 0.6
    bob = int(abs(math.sin(frame * speed)) * 3 * scale)
    pygame.draw.ellipse(screen, SHADOW, (x - size, y + size - 4, 2 * size, 8))
    if kind == "runner":
        # two legs that swing while it runs
        swing = int(math.sin(frame * speed) * 4 * scale)
        pygame.draw.line(screen, darker(color), (x - 3, y + 2), (x - 3 + swing, y + size + 3), 3)
        pygame.draw.line(screen, darker(color), (x + 3, y + 2), (x + 3 - swing, y + size + 3), 3)
    y -= bob
    pygame.draw.circle(screen, darker(color), (x, y + 2), size)
    pygame.draw.circle(screen, color, (x, y), size)
    pygame.draw.circle(screen, (255, 255, 255), (x - size // 2, y - size // 2), max(1, size // 5))
    if kind == "soldier":
        helmet = pygame.Rect(x - size, y - size, 2 * size, 2 * size)
        pygame.draw.arc(screen, (70, 80, 60), helmet, 0.3, 2.85, max(2, int(6 * scale)))
    draw_eyes(screen, x, y, size, facing)


def draw_health(screen, center, hp, max_hp):
    # only shown once the enemy has been hit
    if hp >= max_hp:
        return
    x, y = center
    share = max(hp, 0) / max_hp
    color = (70, 220, 90)
    if share < 0.6:
        color = (240, 200, 60)
    if share < 0.3:
        color = (230, 60, 60)
    pygame.draw.rect(screen, (20, 20, 20), (x - 17, y - 27, 34, 7), border_radius=3)
    pygame.draw.rect(screen, color, (x - 15, y - 25, int(30 * share), 3), border_radius=2)
