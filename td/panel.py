# The side panel of the game window: wave, lives, gold, the next wave and a message.

import pygame

from td.enemies import WAVES, wave_mix

TEXT_COLOR = (235, 235, 235)


def draw_panel(screen, font, env, message, x, enemy_colors):
    lines = [("wave", f"{env.wave} / {len(WAVES)}"), ("lives", str(env.lives)),
             ("gold", str(env.gold)), ("kills", str(env.kills)),
             ("score", f"{env.score:.0f}")]
    y = 16
    for name, value in lines:
        screen.blit(font.render(f"{name:6s}{value}", True, TEXT_COLOR), (x, y))
        y += 30
    y += 10
    screen.blit(font.render("next wave:", True, TEXT_COLOR), (x, y))
    mix = wave_mix(env.wave)
    for kind in mix:
        if mix[kind] > 0:
            y += 28
            pygame.draw.circle(screen, enemy_colors[kind], (x + 10, y + 10), 8)
            screen.blit(font.render(f"{mix[kind]} {kind}s", True, TEXT_COLOR), (x + 28, y))
    y += 50
    for line in message.split("\n"):
        screen.blit(font.render(line, True, TEXT_COLOR), (x, y))
        y += 26
