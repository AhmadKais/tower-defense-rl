# Enemy types and the waves.
# delay = ticks per step, so a runner moves every tick and a tank every 3 ticks.
# damage = lives lost when the enemy reaches the base.
# Enemies get HP_GROWTH more health with every wave.

ENEMY_TYPES = {
    "runner": {"hp": 4, "delay": 1, "damage": 1},
    "soldier": {"hp": 10, "delay": 2, "damage": 1},
    "tank": {"hp": 30, "delay": 3, "damage": 2},
}
TYPE_NAMES = ["runner", "soldier", "tank"]
HP_GROWTH = 0.15

WAVES = [
    [("soldier", 6)],
    [("runner", 10)],
    [("soldier", 8), ("runner", 6)],
    [("tank", 4), ("soldier", 6)],
    [("runner", 16), ("soldier", 6)],
    [("tank", 6), ("runner", 10)],
    [("soldier", 12), ("tank", 4)],
    [("tank", 8), ("runner", 16)],
]


class Enemy:
    def __init__(self, kind, wave=0):
        info = ENEMY_TYPES[kind]
        self.kind = kind
        self.hp = round(info["hp"] * (1 + HP_GROWTH * wave))
        self.max_hp = self.hp
        self.delay = info["delay"]
        self.damage = info["damage"]
        self.step = 0          # index of its cell on the path
        self.wait = self.delay


def wave_enemies(index):
    # the enemy types of a wave in the order they come in
    kinds = []
    for kind, count in WAVES[index]:
        for i in range(count):
            kinds.append(kind)
    return kinds


def wave_mix(index):
    # how many of each type the wave has, used in the observation
    counts = {}
    for name in TYPE_NAMES:
        counts[name] = 0
    if index < len(WAVES):
        for kind, count in WAVES[index]:
            counts[kind] += count
    return counts
