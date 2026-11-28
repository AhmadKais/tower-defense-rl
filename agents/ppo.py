# PPO (proximal policy optimization), an actor-critic method. The actor gives a
# probability for every legal action, the critic guesses the value of the state.
# After every rollout the actor is pushed towards actions that turned out better than
# expected, but only a little per update (clipping). The formulas are in ppo_math.py.

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from agents.networks import ActorCritic, pick_device
from agents.ppo_math import compute_advantages, ppo_loss


class PPOAgent:
    def __init__(self, obs_shape, n_actions, lr=3e-4, gamma=0.99, lam=0.95, clip=0.2,
                 epochs=4, batch_size=128, rollout_steps=1024, entropy_coef=0.01,
                 value_coef=0.5, reward_scale=0.1):
        self.device = pick_device()
        self.gamma = gamma
        self.lam = lam
        self.clip = clip
        self.epochs = epochs
        self.batch_size = batch_size
        self.rollout_steps = rollout_steps
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.reward_scale = reward_scale
        self.episodes = 0
        self.net = ActorCritic(obs_shape[0]).to(self.device)
        self.extra_loss = None  # imitation.py uses it to keep copying a teacher
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.clear()

    def clear(self):
        self.obs = []
        self.masks = []
        self.actions = []
        self.log_probs = []
        self.values = []
        self.rewards = []
        self.dones = []

    def policy(self, obs, mask):
        x = torch.tensor(obs, device=self.device).unsqueeze(0)
        logits, value = self.net(x)
        legal = torch.tensor(mask, device=self.device).unsqueeze(0)
        return Categorical(logits=logits.masked_fill(~legal, -1e9)), value

    def act(self, env, obs, greedy=False):
        with torch.no_grad():
            dist, value = self.policy(obs, env.legal_mask())
        if greedy:
            return int(dist.probs.argmax())
        return int(dist.sample())

    def sample(self, env, obs):
        # for training: the action plus what PPO needs to remember about it
        mask = env.legal_mask()
        with torch.no_grad():
            dist, value = self.policy(obs, mask)
            action = dist.sample()
        return int(action), float(dist.log_prob(action)), float(value), mask

    def remember(self, obs, mask, action, log_prob, value, reward, done):
        self.obs.append(obs)
        self.masks.append(mask)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.rewards.append(reward * self.reward_scale)
        self.dones.append(float(done))

    def rollout_full(self):
        return len(self.obs) >= self.rollout_steps

    def advantages(self, last_value):
        return compute_advantages(self.rewards, self.values, self.dones, last_value,
                                  self.gamma, self.lam)

    def learn(self, last_obs, last_mask, last_done):
        last_value = 0.0
        if not last_done:
            with torch.no_grad():
                dist, value = self.policy(last_obs, last_mask)
            last_value = float(value)
        advantages, returns = self.advantages(last_value)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        obs = torch.tensor(np.array(self.obs), device=self.device)
        masks = torch.tensor(np.array(self.masks), device=self.device)
        actions = torch.tensor(self.actions, device=self.device)
        old_log_probs = torch.tensor(self.log_probs, device=self.device)
        advantages = torch.tensor(advantages, device=self.device)
        returns = torch.tensor(returns, device=self.device)

        n = len(self.actions)
        for epoch in range(self.epochs):
            order = torch.randperm(n)
            for start in range(0, n, self.batch_size):
                idx = order[start:start + self.batch_size]
                loss = ppo_loss(self.net, obs[idx], masks[idx], actions[idx],
                                old_log_probs[idx], advantages[idx], returns[idx],
                                self.clip, self.value_coef, self.entropy_coef)
                if self.extra_loss is not None:
                    loss = loss + self.extra_loss()
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.optimizer.step()
        self.clear()

    def end_episode(self):
        self.episodes += 1

    def save(self, path):
        torch.save(self.net.state_dict(), path)

    def load(self, path):
        self.net.load_state_dict(torch.load(path, map_location=self.device))
