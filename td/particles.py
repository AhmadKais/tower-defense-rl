# Small moving things: the bullets from the towers and the pieces that fly
# away when an enemy dies or reaches the base.

import math
import random

import pygame


class Particles:
    def __init__(self):
        self.pieces = []
        self.rng = random.Random(5)

    def burst(self, x, y, color, count=14):
        for i in range(count):
            angle = self.rng.random() * 2 * math.pi
            speed = 1.5 + self.rng.random() * 3.0
            self.pieces.append({"x": x, "y": y, "dx": math.cos(angle) * speed,
                                "dy": math.sin(angle) * speed - 1.5,
                                "life": 16 + self.rng.randrange(10), "color": color})

    def draw(self, screen):
        still_alive = []
        for piece in self.pieces:
            piece["x"] += piece["dx"]
            piece["y"] += piece["dy"]
            piece["dy"] += 0.25    # they fall down a little
            piece["life"] -= 1
            size = max(1, piece["life"] // 6)
            pygame.draw.circle(screen, piece["color"], (int(piece["x"]), int(piece["y"])), size)
            if piece["life"] > 0:
                still_alive.append(piece)
        self.pieces = still_alive

    def clear(self):
        self.pieces = []


def draw_bullets(screen, shots, progress, center):
    # a bullet flies from the gun to the enemy during the tick and sparks when it hits
    share = progress * 1.5 + 0.3
    for tower, cell in shots:
        start = center(tower)
        end = center(cell)
        if share < 1.0:
            x = int(start[0] + (end[0] - start[0]) * share)
            y = int(start[1] + (end[1] - start[1]) * share)
            pygame.draw.circle(screen, (255, 200, 80), (x, y), 6)
            pygame.draw.circle(screen, (255, 250, 220), (x, y), 3)
        else:
            for i in range(4):
                angle = i * math.pi / 2 + 0.4
                tip = (int(end[0] + math.cos(angle) * 9), int(end[1] + math.sin(angle) * 9))
                pygame.draw.line(screen, (255, 240, 160), end, tip, 2)
