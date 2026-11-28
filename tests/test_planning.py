# Tests for the action scores (what the agent thinks) and the planner.
#   python -m unittest tests.test_planning -v

import unittest

from agents.baselines import GreedyAgent
from agents.imitation import copy_teacher, teacher_games
from agents.planner import PlannerAgent
from agents.ppo import PPOAgent
from agents.scores import action_scores, best_actions
from td.env import TowerDefenseEnv

SMALL = """
......
S....B
......
"""


class TestScores(unittest.TestCase):
    def test_best_action_gets_one_and_illegal_ones_zero(self):
        env = TowerDefenseEnv("open")
        scores = action_scores(GreedyAgent(), "greedy", env, env.get_observation())
        mask = env.legal_mask()
        highest = 0.0
        for action in range(env.n_actions):
            if not mask[action]:
                self.assertEqual(scores[action], 0.0)
            highest = max(highest, scores[action])
        self.assertEqual(highest, 1.0)

    def test_best_actions_are_sorted(self):
        scores = [0.1, 0.9, 0.5, 0.7]
        self.assertEqual(best_actions(scores, [0, 1, 2, 3], 3), [1, 3, 2])


class TestPlanner(unittest.TestCase):
    def test_planner_picks_a_legal_move_and_leaves_the_game_alone(self):
        env = TowerDefenseEnv(SMALL)
        shape = (env.n_channels, env.height, env.width)
        planner = PlannerAgent(PPOAgent(shape, env.n_actions), "ppo", candidates=2)
        obs = env.reset()
        version = env.version
        action = planner.act(env, obs)
        self.assertTrue(env.legal_mask()[action])
        # the planner plays in copies, the real game must not change
        self.assertEqual(env.version, version)
        self.assertEqual(env.wave, 0)


class TestImitation(unittest.TestCase):
    def test_copies_the_teacher(self):
        env = TowerDefenseEnv(SMALL)
        shape = (env.n_channels, env.height, env.width)
        student = PPOAgent(shape, env.n_actions)
        observations, masks, actions = teacher_games(env, GreedyAgent(), 2)
        copy_teacher(student, observations, masks, actions, epochs=300)
        obs = env.reset()
        self.assertEqual(student.act(env, obs, greedy=True), GreedyAgent().act(env, obs))


if __name__ == "__main__":
    unittest.main()
