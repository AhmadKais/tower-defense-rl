# Approximate Q-learning with a linear model over hand made features.
#   Q(s, a) = w . f(s, a)
#   diff    = r + gamma * max Q(s', a') - Q(s, a)
#   w_i    += alpha * diff * f_i(s, a)

import json
import random

from agents.features import all_features


class ApproxQAgent:
    def __init__(self, alpha=0.05, gamma=0.95, eps_start=1.0, eps_end=0.05,
                 eps_episodes=500, reward_scale=0.1):
        self.alpha = alpha
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_episodes = eps_episodes
        self.reward_scale = reward_scale  # wave rewards go up to about 30
        self.episodes = 0
        self.weights = {}
        self.cache_game = None
        self.cache_id = None
        self.cache = None

    def epsilon(self):
        progress = min(1.0, self.episodes / self.eps_episodes)
        return self.eps_start + progress * (self.eps_end - self.eps_start)

    def features(self, env):
        # the features of the current state, worked out once per state
        # the same version number can come up in another game, so check the game too
        if self.cache_game is not env or self.cache_id != env.version:
            self.cache = all_features(env)
            self.cache_game = env
            self.cache_id = env.version
        return self.cache

    def q_value(self, features):
        total = 0.0
        for name in features:
            if name in self.weights:
                total += self.weights[name] * features[name]
        return total

    def best(self, env):
        best_action = None
        best_q = None
        all_actions = self.features(env)
        for action in all_actions:
            q = self.q_value(all_actions[action])
            if best_q is None or q > best_q:
                best_q = q
                best_action = action
        return best_action, best_q

    def act(self, env, obs=None, greedy=False):
        if not greedy and random.random() < self.epsilon():
            return random.choice(env.legal_actions())
        action, q = self.best(env)
        return action

    def update(self, features, reward, env, done):
        # features of the action taken; env is already in the next state
        target = reward * self.reward_scale
        if not done:
            action, best_q = self.best(env)
            target += self.gamma * best_q
        diff = target - self.q_value(features)
        for name in features:
            old = 0.0
            if name in self.weights:
                old = self.weights[name]
            self.weights[name] = old + self.alpha * diff * features[name]

    def end_episode(self):
        self.episodes += 1

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.weights, f, indent=2)

    def load(self, path):
        with open(path) as f:
            self.weights = json.load(f)
