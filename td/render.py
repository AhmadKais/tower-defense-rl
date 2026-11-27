# Drawing the game in a pygame window: the board on the left, a side panel on the right.
# Keys while a wave runs: up arrow = faster, down arrow = slower, P = pause.
# Every game tick is drawn as a few frames, so the enemies move smoothly between cells.

import pygame

from td.board import WaveEffects, enemy_facing, enemy_position
from td.coverage import tower_area
from td.decor import center, draw_road, make_grass, make_vignette
from td.enemy_sprites import draw_enemy, draw_health
from td.panel import draw_end_banner, draw_panel
from td.particles import draw_bullets
from td.sprites import CELL, draw_castle, draw_portal, draw_rock, draw_tower, draw_wall

PANEL = 300
SUBSTEPS = 3


class GameView:
    def __init__(self, env, fps=20, title="Tower defense RL"):
        pygame.init()
        self.env = env
        self.fps = fps
        self.screen = pygame.display.set_mode((env.width * CELL + PANEL, env.height * CELL))
        pygame.display.set_caption(title)
        self.fonts = {}
        self.fonts["title"] = pygame.font.SysFont("consolas", 26, bold=True)
        self.fonts["big"] = pygame.font.SysFont("consolas", 24, bold=True)
        self.fonts["text"] = pygame.font.SysFont("consolas", 18)
        self.fonts["small"] = pygame.font.SysFont("consolas", 15)
        self.fonts["huge"] = pygame.font.SysFont("consolas", 64, bold=True)
        self.clock = pygame.time.Clock()
        self.closed = False
        self.paused = False
        self.message = ""
        self.frame = 0
        self.effects = WaveEffects()
        self.grass = make_grass(env.height, env.width)
        self.vignette = make_vignette(env.height, env.width)
        # the board is drawn on its own surface, so it can shake when the base is hit
        self.board = pygame.Surface((env.width * CELL, env.height * CELL))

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

    def draw(self, enemies=None, shots=None, hover=None, progress=0.0):
        if self.closed:
            return
        env = self.env
        board = self.board
        self.frame += 1
        board.blit(self.grass, (0, 0))
        draw_road(board, env.path)
        for r in range(env.height):
            for c in range(env.width):
                if env.rocks[r, c]:
                    draw_rock(board, c * CELL, r * CELL)
                elif env.walls[r, c]:
                    draw_wall(board, c * CELL, r * CELL)
        draw_portal(board, center(env.spawn), self.frame)
        draw_castle(board, center(env.base), self.frame, self.effects.hurt > 0)
        if hover is not None:
            glow = pygame.Surface((CELL, CELL), pygame.SRCALPHA)
            glow.fill((90, 150, 255, 70))
            for cell in tower_area(hover, env.height, env.width):
                board.blit(glow, (cell[1] * CELL, cell[0] * CELL))

        # the guns flash at the start of a tick, then the bullets fly
        shooting = set()
        if shots is not None and progress < 0.3:
            for tower, cell in shots:
                shooting.add(tower)
        for tower in env.towers:
            draw_tower(board, center(tower), self.effects.gun_angle(tower), tower in shooting)
        if enemies is not None:
            for enemy in enemies:
                position = enemy_position(env.path, enemy, progress)
                facing = enemy_facing(env.path, enemy)
                draw_enemy(board, enemy.kind, position, 1.0, self.frame, facing)
                draw_health(board, position, enemy.hp, enemy.max_hp)
        if shots is not None:
            draw_bullets(board, shots, progress, center)
        self.effects.draw(board, self.fonts["text"])
        board.blit(self.vignette, (0, 0))
        self.effects.draw_title(board, self.fonts["huge"])

        self.screen.fill((0, 0, 0), (0, 0, board.get_width(), board.get_height()))
        self.screen.blit(board, self.effects.shake())
        speed = f"speed {self.fps} ticks/s"
        if self.paused:
            speed += "   PAUSED"
        draw_panel(self.screen, self.fonts, env, self.message, env.width * CELL, speed)
        if env.done:
            draw_end_banner(self.screen, self.fonts, board.get_width(), board.get_height(),
                            env.won)
        pygame.display.flip()

    def new_tick(self, enemies, shots):
        self.effects.new_tick(self.env, enemies, shots)

    def on_tick(self, enemies, shots):
        # called by the wave every tick
        self.new_tick(enemies, shots)
        for i in range(SUBSTEPS):
            self.draw(enemies, shots, progress=i / SUBSTEPS)
            self.events()
            while self.paused and not self.closed:
                self.draw(enemies, shots, progress=i / SUBSTEPS)
                self.events()
                self.clock.tick(20)
            self.clock.tick(self.fps * SUBSTEPS)

    def wait(self, milliseconds):
        if not self.closed:
            pygame.time.wait(milliseconds)

    def close(self):
        if not self.closed:
            self.closed = True
            pygame.quit()
