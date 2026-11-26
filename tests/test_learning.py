# Checks that an agent really learns from the reward: after a short training on a
# small map it must play clearly better than before training. Takes about 20 seconds.
#   python -m unittest tests.test_learning -v

import random
import unittest

from agents.approx_q import ApproxQAgent
from agents.training import evaluate, run_episode
from td.env import TowerDefenseEnv

SMALL = """
........
........
S......B
........
........
"""


class TestLearning(unittest.TestCase):
    def test_approximate_q_learning_improves(self):
        for seed in range(3):
            random.seed(seed)
            env = TowerDefenseEnv(SMALL, seed=seed)
            agent = ApproxQAgent(eps_episodes=40)
            # untrained, every action has Q = 0, so it starts the wave without building
            before = evaluate(env, agent, 1)["score"]
            for episode in range(60):
                run_episode(env, agent, "approxq")
            after = evaluate(env, agent, 1)["score"]
            self.assertGreater(after, before + 10)


if __name__ == "__main__":
    unittest.main()
