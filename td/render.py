# Drawing the game in a pygame window: the board on the left, a side panel on the right.
# Keys: up arrow = faster, down arrow = slower, P = pause, T = show what the agent thinks.
# Every game tick is drawn as a few frames, so the enemies move smoothly between cells.
# The board is drawn as pixel art on a small surface, then made bigger (pixel_art.py).
# Text, numbers and the agent's thoughts are drawn after that, at full size.

import pygame

from td.board import WaveEffects
from td.decor import draw_ground, draw_hover, make_grass, make_vignette
from td.overlay import draw_overlay
from td.panel import draw_end_banner, draw_panel, make_fonts
from td.sprites import CELL, LOW
from td.units import draw_units

PANEL = 300
SUBSTEPS = 3


class GameView:
    def __init__(self, env, fps=20, title="Tower defense RL"):
        pygame.init()
        self.env = env
        self.fps = fps
        self.screen = pygame.display.set_mode((env.width * CELL + PANEL, env.height * CELL))
        pygame.display.set_caption(title)
        self.fonts = make_fonts()
        self.clock = pygame.time.Clock()
        self.closed = False
        self.paused = False
        self.message = ""
        self.thoughts = None      # action scores of the agent, set by play.py
        self.show_thoughts = True
        self.frame = 0
        self.effects = WaveEffects()
        self.grass = make_grass(env.height, env.width)
        self.vignette = make_vignette(env.height, env.width)
        # the board is drawn on its own surface, so it can shake when the base is hit
        self.board = pygame.Surface((env.width * CELL, env.height * CELL))
        self.low = pygame.Surface((env.width * LOW, env.height * LOW))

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
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_t:
                self.show_thoughts = not self.show_thoughts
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
        low = self.low
        self.frame += 1
        draw_ground(low, env, self.grass, self.effects.hurt > 0)
        draw_units(low, env, enemies, shots, progress, self.frame)
        self.effects.draw_pieces(low)
        pygame.transform.scale(low, board.get_size(), board)   # no smoothing: pixel art

        draw_hover(board, env, hover)
        if self.thoughts is not None and self.show_thoughts and enemies is None:
            draw_overlay(board, env, self.thoughts, self.fonts["small"])
        self.effects.draw_numbers(board, self.fonts["text"])
        board.blit(self.vignette, (0, 0))
        self.effects.draw_title(board, self.fonts["huge"])

        self.screen.fill((0, 0, 0), (0, 0, board.get_width(), board.get_height()))
        self.screen.blit(board, self.effects.shake())
        draw_panel(self.screen, self.fonts, env, self.message, env.width * CELL,
                   self.fps, self.paused)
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
