# Tests for the game rules, on small maps where the answer is known.
#   python -m unittest -v

import unittest

from td import rules
from td.env import TowerDefenseEnv
from td.legal import START, TOWER, WALL
from td.maps import parse_map
from td.paths import distance_field, shortest_path

# a straight corridor: the enemies have only one way to the base
CORRIDOR = """
#####
S...B
#####
"""


class TestPaths(unittest.TestCase):
    def test_distances_on_a_corridor(self):
        rocks, spawn, base = parse_map(CORRIDOR)
        dist = distance_field(rocks, base)
        self.assertEqual(dist[spawn], 4)
        self.assertEqual(dist[0, 0], -1)  # rocks can't be reached

    def test_path_goes_from_spawn_to_base(self):
        rocks, spawn, base = parse_map(CORRIDOR)
        path = shortest_path(distance_field(rocks, base), spawn)
        self.assertEqual(path, [(1, 0), (1, 1), (1, 2), (1, 3), (1, 4)])

    def test_no_path_when_cut_off(self):
        rocks, spawn, base = parse_map(CORRIDOR)
        rocks[1, 2] = True
        self.assertIsNone(shortest_path(distance_field(rocks, base), spawn))


class TestPlacing(unittest.TestCase):
    def test_wall_makes_the_path_longer(self):
        env = TowerDefenseEnv("open")
        before = len(env.path)
        env.step(env.encode(WALL, (4, 5)))  # right on the straight path
        self.assertEqual(len(env.path), before + 2)
        self.assertEqual(env.gold, rules.START_GOLD - rules.WALL_COST)

    def test_cannot_cut_off_the_enemies(self):
        env = TowerDefenseEnv(CORRIDOR)
        mask = env.legal_mask()
        for c in range(1, 4):
            self.assertFalse(mask[env.encode(WALL, (1, c))])
            self.assertFalse(mask[env.encode(TOWER, (1, c))])
        self.assertTrue(mask[env.start_action])

    def test_cannot_build_on_rocks_spawn_or_base(self):
        env = TowerDefenseEnv("rocks")
        mask = env.legal_mask()
        self.assertFalse(mask[env.encode(WALL, (1, 2))])  # a rock
        self.assertFalse(mask[env.encode(WALL, env.spawn)])
        self.assertFalse(mask[env.encode(TOWER, env.base)])

    def test_not_enough_gold(self):
        env = TowerDefenseEnv("open")
        env.gold = rules.TOWER_COST - 1
        env.mask = None
        mask = env.legal_mask()
        self.assertFalse(mask[env.encode(TOWER, (0, 0))])
        self.assertTrue(mask[env.encode(WALL, (0, 0))])

    def test_encode_and_decode(self):
        env = TowerDefenseEnv("open")
        self.assertEqual(env.decode(env.encode(TOWER, (2, 7))), (TOWER, (2, 7)))
        self.assertEqual(env.decode(env.start_action), (START, None))


class TestWaves(unittest.TestCase):
    def test_no_towers_means_every_enemy_gets_through(self):
        env = TowerDefenseEnv("open")
        obs, reward, done, info = env.step(env.start_action)
        self.assertEqual(info["wave kills"], 0)
        self.assertEqual(info["wave lives lost"], 6)  # wave 1 has 6 soldiers
        self.assertEqual(reward, -6 * rules.LIFE_PENALTY)
        self.assertEqual(env.gold, rules.START_GOLD + rules.WAVE_GOLD)

    def test_towers_kill_enemies(self):
        env = TowerDefenseEnv("open")
        env.step(env.encode(TOWER, (3, 5)))
        env.step(env.encode(TOWER, (5, 5)))
        obs, reward, done, info = env.step(env.start_action)
        self.assertGreater(info["wave kills"], 0)
        self.assertEqual(info["wave kills"] + info["wave lives lost"], 6)

    def test_game_ends_when_lives_run_out(self):
        env = TowerDefenseEnv("open")
        while not env.done:
            env.step(env.start_action)
        self.assertEqual(env.lives, 0)
        self.assertFalse(env.won)
        self.assertRaises(RuntimeError, env.step, env.start_action)

    def test_observation_shape(self):
        env = TowerDefenseEnv("open")
        obs = env.get_observation()
        self.assertEqual(obs.shape, (env.n_channels, env.height, env.width))


if __name__ == "__main__":
    unittest.main()
