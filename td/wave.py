# Plays one wave, tick by tick.
# Each tick: a new enemy may come in, every tower shoots the enemy in its range that
# is closest to the base, dead enemies are removed, then the enemies move.

from td.coverage import in_range
from td.enemies import Enemy, wave_enemies
from td.rules import MAX_TICKS, SPAWN_GAP, TOWER_DAMAGE


def towers_per_cell(path, towers):
    # for every step of the path, the towers that can shoot at it
    covering = []
    for cell in path:
        ids = []
        for i in range(len(towers)):
            if in_range(towers[i], cell):
                ids.append(i)
        covering.append(ids)
    return covering


def pick_target(tower_id, enemies, covering):
    target = None
    for enemy in enemies:
        if enemy.hp <= 0:
            continue
        if tower_id not in covering[enemy.step]:
            continue
        if target is None or enemy.step > target.step:
            target = enemy
    return target


def simulate_wave(env, on_tick=None):
    # returns (kills, lives lost). on_tick(enemies, shots) is called every tick
    # so the game can be drawn while the wave runs.
    path = env.path
    covering = towers_per_cell(path, env.towers)
    waiting = wave_enemies(env.waves, env.wave)
    enemies = []
    kills = 0
    lives_lost = 0
    tick = 0
    while (len(waiting) > 0 or len(enemies) > 0) and tick < MAX_TICKS:
        if tick % SPAWN_GAP == 0 and len(waiting) > 0:
            enemies.append(Enemy(waiting.pop(0), env.wave))

        shots = []
        for i in range(len(env.towers)):
            target = pick_target(i, enemies, covering)
            if target is not None:
                target.hp -= TOWER_DAMAGE
                shots.append((env.towers[i], path[target.step]))

        still_alive = []
        for enemy in enemies:
            if enemy.hp <= 0:
                kills += 1
                continue
            enemy.wait -= 1
            if enemy.wait == 0:
                enemy.step += 1
                enemy.wait = enemy.delay
            if enemy.step == len(path) - 1:
                lives_lost += enemy.damage
            else:
                still_alive.append(enemy)
        enemies = still_alive

        if on_tick is not None:
            on_tick(enemies, shots)
        tick += 1
    return kills, lives_lost
