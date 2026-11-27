# Planning with the game as a model, the idea behind AlphaZero in a very small form.
# Before every move:
#   1. take the few actions the base agent (trained PPO) likes most
#   2. for each one, copy the game, make that move in the copy, and let the base
#      agent play the copy to the end
#   3. make the move whose copy ended with the most reward
# The base agent learned without knowing the rules (model-free). The planner uses the
# real rules of the game to look ahead (model-based), so it can fix the base agent's
# mistakes, at the price of playing many games in its head for every move.

import copy

from agents.scores import best_actions, raw_scores


class PlannerAgent:
    def __init__(self, base, base_kind="ppo", candidates=3):
        self.base = base
        self.base_kind = base_kind
        self.candidates = candidates

    def copy_game(self, env):
        # the drawing function can't be copied, so it is taken off while copying
        on_tick = env.on_tick
        env.on_tick = None
        game = copy.deepcopy(env)
        env.on_tick = on_tick
        return game

    def finish_game(self, game):
        # the base agent plays the copy to the end, returns the reward it collects
        total = 0.0
        obs = game.get_observation()
        while not game.done:
            action = self.base.act(game, obs, greedy=True)
            obs, reward, done, info = game.step(action)
            total += reward
        return total

    def act(self, env, obs, greedy=True):
        scores = raw_scores(self.base, self.base_kind, env, obs)
        legal = env.legal_actions()
        best_action = None
        best_total = None
        for action in best_actions(scores, legal, self.candidates):
            game = self.copy_game(env)
            obs_after, reward, done, info = game.step(action)
            total = reward + self.finish_game(game)
            if best_total is None or total > best_total:
                best_total = total
                best_action = action
        return best_action
