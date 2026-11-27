# What moves during a wave: the towers turning and firing, the enemies walking,
# and the bullets.

from td.board import enemy_facing, enemy_position
from td.decor import center
from td.enemy_sprites import draw_enemy, draw_health
from td.particles import draw_bullets
from td.sprites import draw_tower


def draw_units(board, env, effects, enemies, shots, progress, frame):
    # the guns flash at the start of a tick, then the bullets fly
    shooting = set()
    if shots is not None and progress < 0.3:
        for tower, cell in shots:
            shooting.add(tower)
    for tower in env.towers:
        draw_tower(board, center(tower), effects.gun_angle(tower), tower in shooting)
    if enemies is not None:
        for enemy in enemies:
            position = enemy_position(env.path, enemy, progress)
            facing = enemy_facing(env.path, enemy)
            draw_enemy(board, enemy.kind, position, 1.0, frame, facing)
            draw_health(board, position, enemy.hp, enemy.max_hp)
    if shots is not None:
        draw_bullets(board, shots, progress, center)
