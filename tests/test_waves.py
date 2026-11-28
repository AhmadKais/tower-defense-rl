# Tests for hard mode: random waves, and the grids that show the waves to come.
#   python -m unittest tests.test_waves -v

import random
import unittest

from td.enemies import MAX_OF_A_TYPE, make_random_waves
from td.env import TowerDefenseEnv
from td.observation import N_CHANNELS


class TestRandomWaves(unittest.TestCase):
    def test_eight_waves_and_no_floods(self):
        waves = make_random_waves(random.Random(3))
        self.assertEqual(len(waves), 8)
        for wave in waves:
            for kind, count in wave:
                self.assertTrue(1 <= count <= MAX_OF_A_TYPE)

    def test_every_game_gets_new_waves(self):
        env = TowerDefenseEnv("open", seed=0, random_waves=True)
        first = env.waves
        env.reset()
        self.assertNotEqual(first, env.waves)


class TestSeeWaves(unittest.TestCase):
    def test_three_more_grids(self):
        env = TowerDefenseEnv("open", seed=0, see_waves=True)
        obs = env.reset()
        self.assertEqual(obs.shape[0], N_CHANNELS + 3)
        self.assertEqual(env.n_channels, N_CHANNELS + 3)

    def test_the_danger_goes_down_after_a_wave(self):
        env = TowerDefenseEnv("open", seed=0, see_waves=True)
        before = env.reset()[N_CHANNELS:].sum()
        after = env.step(env.start_action)[0][N_CHANNELS:].sum()
        self.assertGreater(before, 0.0)
        self.assertLess(after, before)

    def test_normal_game_is_unchanged(self):
        env = TowerDefenseEnv("open", seed=0)
        self.assertEqual(env.reset().shape[0], N_CHANNELS)


if __name__ == "__main__":
    unittest.main()
