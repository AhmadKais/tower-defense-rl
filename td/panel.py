# The side panel of the game window: wave, lives, gold, score, the next wave,
# a message and the keys. Also the banner at the end of the game.

import pygame

from td.enemies import wave_mix
from td.enemy_sprites import draw_enemy
from td.rules import START_LIVES
from td.sprites import draw_coin, draw_heart

BACKGROUND = (28, 32, 40)
CARD = (40, 46, 58)
TEXT = (235, 235, 235)
DIM = (150, 156, 170)
GOLD = (250, 205, 60)


def draw_card(screen, x, y, width, height):
    pygame.draw.rect(screen, CARD, (x, y, width, height), border_radius=8)
    pygame.draw.rect(screen, (60, 68, 84), (x, y, width, height), 1, border_radius=8)


def make_fonts():
    fonts = {}
    fonts["title"] = pygame.font.SysFont("consolas", 26, bold=True)
    fonts["big"] = pygame.font.SysFont("consolas", 24, bold=True)
    fonts["text"] = pygame.font.SysFont("consolas", 18)
    fonts["small"] = pygame.font.SysFont("consolas", 15)
    fonts["huge"] = pygame.font.SysFont("consolas", 64, bold=True)
    return fonts


def draw_panel(screen, fonts, env, message, x, fps, paused):
    width = screen.get_width() - x
    pygame.draw.rect(screen, BACKGROUND, (x, 0, width, screen.get_height()))
    pygame.draw.line(screen, (70, 78, 96), (x, 0), (x, screen.get_height()), 3)
    left = x + 16
    inner = width - 32

    screen.blit(fonts["title"].render("TOWER DEFENSE", True, GOLD), (left, 12))

    # the wave number and one block per wave
    waves = len(env.waves)
    wave = min(env.wave + 1, waves)
    screen.blit(fonts["text"].render(f"WAVE {wave} / {waves}", True, TEXT), (left, 50))
    block = inner // waves
    for i in range(waves):
        color = (60, 66, 80)
        if i < env.wave:
            color = (90, 190, 110)
        elif i == env.wave and not env.done:
            color = GOLD
        pygame.draw.rect(screen, color, (left + i * block, 76, block - 4, 8), border_radius=3)

    # lives as hearts, then gold, kills and score
    for i in range(START_LIVES):
        draw_heart(screen, left + i * 18, 98, i < env.lives)
    draw_coin(screen, left, 126)
    screen.blit(fonts["big"].render(str(env.gold), True, GOLD), (left + 24, 120))
    screen.blit(fonts["text"].render(f"kills {env.kills}", True, TEXT), (left + 100, 126))
    screen.blit(fonts["text"].render(f"score {env.score:.0f}", True, TEXT), (left, 156))

    # the next wave
    draw_card(screen, left - 6, 186, inner + 12, 100)
    title = "NEXT WAVE"
    if env.done:
        title = "NO MORE WAVES"
    screen.blit(fonts["small"].render(title, True, DIM), (left + 4, 192))
    row = 216
    if not env.done:
        mix = wave_mix(env.waves, env.wave)
        for kind in mix:
            if mix[kind] > 0:
                draw_enemy(screen, kind, (left + 20, row + 12), 0.8)
                label = fonts["text"].render(f"{mix[kind]} x {kind}", True, TEXT)
                screen.blit(label, (left + 44, row + 2))
                row += 32

    # the message from the game or the player
    row = 302
    for line in message.split("\n"):
        screen.blit(fonts["text"].render(line, True, TEXT), (left, row))
        row += 22

    # the keys and the speed at the bottom
    bottom = screen.get_height() - 46
    screen.blit(fonts["small"].render("up/down: speed  P: pause  T: AI", True, DIM), (left, bottom))
    speed_text = f"speed {fps} ticks/s"
    if paused:
        speed_text += "   PAUSED"
    screen.blit(fonts["small"].render(speed_text, True, DIM), (left, bottom + 20))


def draw_end_banner(screen, fonts, board_width, board_height, won):
    shade = pygame.Surface((board_width, board_height), pygame.SRCALPHA)
    shade.fill((0, 0, 0, 140))
    screen.blit(shade, (0, 0))
    text = "VICTORY!"
    color = GOLD
    if not won:
        text = "DEFEAT"
        color = (230, 70, 70)
    label = fonts["huge"].render(text, True, color)
    screen.blit(label, ((board_width - label.get_width()) // 2,
                        (board_height - label.get_height()) // 2))
