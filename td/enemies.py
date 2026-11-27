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
MAX_OF_A_TYPE = 30   # so a random wave is never a flood of runners
RANDOM_WAVE_STRENGTH = 1.7  # tuned so greedy wins about as often as with the fixed waves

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


def wave_enemies(waves, index):
    # the enemy types of a wave in the order they come in
    kinds = []
    for kind, count in waves[index]:
        for i in range(count):
            kinds.append(kind)
    return kinds


def wave_mix(waves, index):
    # how many of each type the wave has, used in the observation
    counts = {}
    for name in TYPE_NAMES:
        counts[name] = 0
    if index < len(waves):
        for kind, count in waves[index]:
            counts[kind] += count
    return counts


def threat(kind):
    # about how much tower fire it takes to stop one enemy of this type, times the
    # lives it costs: health / ticks per step (fast ones are in range for less time)
    info = ENEMY_TYPES[kind]
    return info["hp"] / info["delay"] * info["damage"]


def wave_threat(wave):
    total = 0.0
    for kind, count in wave:
        total += threat(kind) * count
    return total


def make_random_waves(rng, strength=RANDOM_WAVE_STRENGTH):
    # 8 waves with a random mix of enemies. Each one is about as dangerous as the
    # fixed wave with the same number, so every game is different and the agent has
    # to look at what is coming.
    waves = []
    for fixed in WAVES:
        budget = wave_threat(fixed) * strength
        kinds = rng.sample(TYPE_NAMES, 2)
        share = 0.3 + 0.4 * rng.random()
        if rng.random() < 0.3:
            share = 1.0  # sometimes only one type
        wave = []
        count = round(budget * share / threat(kinds[0]))
        wave.append((kinds[0], min(MAX_OF_A_TYPE, max(1, count))))
        if share < 1.0:
            count = round(budget * (1 - share) / threat(kinds[1]))
            wave.append((kinds[1], min(MAX_OF_A_TYPE, max(1, count))))
        waves.append(wave)
    return waves
