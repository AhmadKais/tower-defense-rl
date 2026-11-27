# Pieces of the board picture: the grass, the road the enemies walk on, where an
# enemy is between two cells, and the effects of a wave (gun turning, kills, base hits).

import math
import random

import pygame

from td.sprites import CELL, GRASS, GRASS_DARK, ROAD, ROAD_EDGE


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
    for i in range(width * height * 3):
        x = rng.randrange(width * CELL)
        y = rng.randrange(height * CELL)
        pygame.draw.line(surface, (80, 140, 80), (x, y), (x + 2, y - 4), 1)
    return surface


def draw_road(screen, path):
    for color, width in [(ROAD_EDGE, 36), (ROAD, 28)]:
        for i in range(len(path)):
            pygame.draw.circle(screen, color, center(path[i]), width // 2)
            if i > 0:
                pygame.draw.line(screen, color, center(path[i - 1]), center(path[i]), width)


def enemy_position(path, enemy, progress):
    # between its cell and the next one, by how far it is in its wait
    here = center(path[enemy.step])
    there = center(path[min(enemy.step + 1, len(path) - 1)])
    share = (enemy.delay - enemy.wait + progress) / enemy.delay
    return (int(here[0] + (there[0] - here[0]) * share),
            int(here[1] + (there[1] - here[1]) * share))


class WaveEffects:
    def __init__(self):
        self.aim = {}          # tower cell -> angle of its gun
        self.effects = []      # explosions and floating numbers
        self.hurt = 0          # frames left of the red base after a hit
        self.last_enemies = []

    def new_tick(self, path, base, enemies, shots):
        # turns the guns and starts the effects for the enemies that just left the board
        for tower, cell in shots:
            here = center(tower)
            there = center(cell)
            self.aim[tower] = math.atan2(there[1] - here[1], there[0] - here[0])
        for enemy in self.last_enemies:
            if enemy in enemies:
                continue
            if enemy.hp <= 0:
                x, y = enemy_position(path, enemy, 0.0)
                self.effects.append({"x": x, "y": y, "age": 0, "text": "+1",
                                     "color": (255, 230, 120)})
            else:
                x, y = center(base)
                self.effects.append({"x": x, "y": y, "age": 0, "text": f"-{enemy.damage}",
                                     "color": (255, 90, 90)})
                self.hurt = 12
        self.last_enemies = list(enemies)

    def gun_angle(self, tower):
        if tower in self.aim:
            return self.aim[tower]
        return -math.pi / 2   # pointing up before the first shot

    def draw(self, screen, font):
        still_running = []
        for effect in self.effects:
            age = effect["age"]
            if effect["text"] == "+1" and age < 10:
                pygame.draw.circle(screen, (255, 200, 90), (effect["x"], effect["y"]),
                                   6 + age * 2, 3)
            label = font.render(effect["text"], True, effect["color"])
            screen.blit(label, (effect["x"] - 12, effect["y"] - 30 - age))
            effect["age"] += 1
            if effect["age"] < 24:
                still_running.append(effect)
        self.effects = still_running
        if self.hurt > 0:
            self.hurt -= 1
