# Drawing the game in a pygame window: the board on the left, a side panel on the right.
# Keys while a wave runs: up arrow = faster, down arrow = slower, P = pause.

import pygame

from td.coverage import tower_area
from td.panel import draw_panel

CELL = 56
PANEL = 300
COLORS = {
    "empty": (34, 40, 49), "grid": (44, 52, 64), "rock": (90, 90, 96),
    "wall": (176, 128, 80), "tower": (70, 130, 230), "spawn": (80, 200, 120),
    "base": (230, 80, 80), "path": (60, 70, 86), "text": (235, 235, 235),
    "runner": (250, 210, 70), "soldier": (240, 140, 60), "tank": (200, 70, 200),
    "shot": (255, 255, 180), "range": (70, 130, 230),
}
ENEMY_SIZES = {"runner": 9, "soldier": 12, "tank": 16}


class GameView:
    def __init__(self, env, fps=20, title="Tower defense RL"):
        pygame.init()
        self.env = env
        self.fps = fps
        self.screen = pygame.display.set_mode((env.width * CELL + PANEL, env.height * CELL))
        pygame.display.set_caption(title)
        self.font = pygame.font.SysFont("consolas", 20)
        self.big_font = pygame.font.SysFont("consolas", 28, bold=True)
        self.clock = pygame.time.Clock()
        self.closed = False
        self.paused = False
        self.message = ""

    def events(self):
        # handles quitting and the speed keys, returns the other events for the caller
        others = []
        if self.closed:
            return others
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return []
            if event.type == pygame.KEYDOWN and event.key == pygame.K_UP:
                self.fps = min(120, self.fps * 2)
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_DOWN:
                self.fps = max(1, self.fps // 2)
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_p:
                self.paused = not self.paused
            else:
                others.append(event)
        return others

    def cell_at(self, pixel):
        r = pixel[1] // CELL
        c = pixel[0] // CELL
        if r < self.env.height and c < self.env.width:
            return (r, c)
        return None

    def draw(self, enemies=None, shots=None, hover=None):
        if self.closed:
            return
        env = self.env
        self.screen.fill(COLORS["empty"])
        on_path = set(env.path)
        for r in range(env.height):
            for c in range(env.width):
                rect = (c * CELL, r * CELL, CELL, CELL)
                color = COLORS["empty"]
                if env.rocks[r, c]:
                    color = COLORS["rock"]
                elif env.walls[r, c]:
                    color = COLORS["wall"]
                elif (r, c) in on_path:
                    color = COLORS["path"]
                pygame.draw.rect(self.screen, color, rect)
                pygame.draw.rect(self.screen, COLORS["grid"], rect, 1)
        self.draw_cell_mark(env.spawn, COLORS["spawn"], "S")
        self.draw_cell_mark(env.base, COLORS["base"], "B")
        if hover is not None:
            for cell in tower_area(hover, env.height, env.width):
                rect = (cell[1] * CELL + 4, cell[0] * CELL + 4, CELL - 8, CELL - 8)
                pygame.draw.rect(self.screen, COLORS["range"], rect, 1)
        for tower in env.towers:
            pygame.draw.circle(self.screen, COLORS["tower"], self.center(tower), CELL // 2 - 8)
        if shots is not None:
            for tower, cell in shots:
                pygame.draw.line(self.screen, COLORS["shot"], self.center(tower), self.center(cell), 2)
        if enemies is not None:
            for enemy in enemies:
                self.draw_enemy(enemy)
        draw_panel(self.screen, self.font, env, self.message, env.width * CELL + 16, COLORS)
        pygame.display.flip()

    def center(self, cell):
        return (cell[1] * CELL + CELL // 2, cell[0] * CELL + CELL // 2)

    def draw_cell_mark(self, cell, color, letter):
        rect = (cell[1] * CELL + 6, cell[0] * CELL + 6, CELL - 12, CELL - 12)
        pygame.draw.rect(self.screen, color, rect, border_radius=8)
        text = self.big_font.render(letter, True, (20, 20, 20))
        self.screen.blit(text, (cell[1] * CELL + CELL // 2 - 8, cell[0] * CELL + CELL // 2 - 14))

    def draw_enemy(self, enemy):
        x, y = self.center(self.env.path[enemy.step])
        size = ENEMY_SIZES[enemy.kind]
        pygame.draw.circle(self.screen, COLORS[enemy.kind], (x, y), size)
        width = int(30 * max(enemy.hp, 0) / enemy.max_hp)
        pygame.draw.rect(self.screen, (60, 220, 90), (x - 15, y - size - 8, width, 4))

    def on_tick(self, enemies, shots):
        # called by the wave every tick
        self.draw(enemies, shots)
        self.events()
        while self.paused and not self.closed:
            self.events()
            self.clock.tick(20)
        self.clock.tick(self.fps)

    def wait(self, milliseconds):
        if not self.closed:
            pygame.time.wait(milliseconds)

    def close(self):
        if not self.closed:
            self.closed = True
            pygame.quit()
