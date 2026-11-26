# Maps for the tower defense game.
#   . = empty   # = rock   S = where the enemies come in   B = the base they attack
# Every map is 9 x 12, so the same network fits all of them.

import numpy as np

from td.paths import distance_field

MAPS = {
    "open": """
............
............
............
............
S..........B
............
............
............
............
""",
    "rocks": """
............
..#......#..
..#..##..#..
.....#......
S....#.....B
.........#..
..#..##..#..
..#.........
............
""",
    # only used to test on a map the agents never trained on
    "unseen": """
S...........
.....#......
.##..#..##..
.....#......
...#....#...
......#.....
..##..#..##.
......#.....
...........B
""",
}


def parse_map(text):
    lines = []
    for line in text.strip().splitlines():
        lines.append(line.strip())
    height = len(lines)
    width = len(lines[0])
    rocks = np.zeros((height, width), dtype=bool)
    spawn = None
    base = None
    for r in range(height):
        if len(lines[r]) != width:
            raise ValueError("all map rows must have the same length")
        for c in range(width):
            char = lines[r][c]
            if char == "#":
                rocks[r, c] = True
            elif char == "S":
                spawn = (r, c)
            elif char == "B":
                base = (r, c)
            elif char != ".":
                raise ValueError("unknown map character: " + char)
    if spawn is None or base is None:
        raise ValueError("a map needs an S and a B")
    return rocks, spawn, base


def random_map(rng, height=9, width=12, rock_fraction=0.12):
    # random rocks, spawn somewhere on the left edge, base on the right edge
    while True:
        rocks = np.zeros((height, width), dtype=bool)
        for r in range(height):
            for c in range(1, width - 1):
                if rng.random() < rock_fraction:
                    rocks[r, c] = True
        spawn = (rng.randrange(height), 0)
        base = (rng.randrange(height), width - 1)
        if distance_field(rocks, base)[spawn] != -1:
            return rocks, spawn, base


def load_map(name, rng=None):
    # a map name, "random", the map text itself (used by the tests),
    # or the path of a text file with a map
    if name == "random":
        return random_map(rng)
    if name in MAPS:
        return parse_map(MAPS[name])
    if "\n" in name:
        return parse_map(name)
    with open(name) as f:
        return parse_map(f.read())
