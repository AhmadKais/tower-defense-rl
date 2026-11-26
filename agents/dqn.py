# DQN agent: a replay buffer, a target network and double DQN.
# Illegal actions (occupied cells, cells that cut the enemies off, no gold) are
# masked out, both when choosing and in the target.

import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from agents.networks import QNetwork
from agents.replay_buffer import ReplayBuffer


class DQNAgent:
    # width 32 with a step every 2 moves was faster, but it stopped DQN from learning
    def __init__(self, obs_shape, n_actions, lr=3e-4, gamma=0.99, batch_size=64,
                 buffer_size=20000, warmup=1000, train_every=1, target_every=500,
                 eps_start=1.0, eps_end=0.05, eps_episodes=1000, reward_scale=0.1,
                 double_dqn=True, width=64):
        self.device = torch.device("cpu")
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        self.gamma = gamma
        self.batch_size = batch_size
        self.warmup = warmup
        self.train_every = train_every
        self.target_every = target_every
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_episodes = eps_episodes
        self.reward_scale = reward_scale
        self.double_dqn = double_dqn
        self.steps = 0
        self.episodes = 0

        channels = obs_shape[0]
        self.net = QNetwork(channels, width).to(self.device)
        self.target = QNetwork(channels, width).to(self.device)
        self.target.load_state_dict(self.net.state_dict())
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size, obs_shape, n_actions)

    @property
    def epsilon(self):
        progress = min(1.0, self.episodes / self.eps_episodes)
        return self.eps_start + progress * (self.eps_end - self.eps_start)

    def q_values(self, obs):
        with torch.no_grad():
            x = torch.tensor(obs, device=self.device).unsqueeze(0)
            return self.net(x)[0].cpu().numpy()

    def act(self, env, obs, greedy=False):
        legal = env.legal_actions()
        if not greedy and random.random() < self.epsilon:
            return random.choice(legal)
        q = self.q_values(obs)
        best = legal[0]
        for action in legal:
            if q[action] > q[best]:
                best = action
        return best

    def remember(self, obs, action, reward, next_obs, done, next_mask):
        self.buffer.add(obs, action, reward * self.reward_scale, next_obs, done, next_mask)
        self.steps += 1
        if self.steps >= self.warmup and self.steps % self.train_every == 0:
            self.train_step()
        if self.steps % self.target_every == 0:
            self.target.load_state_dict(self.net.state_dict())

    def train_step(self):
        batch = self.buffer.sample(self.batch_size)
        obs = torch.tensor(batch[0], device=self.device)
        actions = torch.tensor(batch[1], device=self.device)
        rewards = torch.tensor(batch[2], device=self.device)
        next_obs = torch.tensor(batch[3], device=self.device)
        dones = torch.tensor(batch[4], device=self.device)
        masks = torch.tensor(batch[5], device=self.device)

        q = self.net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            target_q = self.target(next_obs).masked_fill(~masks, -1e9)
            if self.double_dqn:
                # the online net picks the next action, the target net scores it
                online_q = self.net(next_obs).masked_fill(~masks, -1e9)
                best_next = online_q.argmax(1, keepdim=True)
                next_value = target_q.gather(1, best_next).squeeze(1)
            else:
                next_value = target_q.max(1).values
            target = rewards + self.gamma * (1 - dones) * next_value

        loss = F.smooth_l1_loss(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 10)
        self.optimizer.step()

    def end_episode(self):
        self.episodes += 1

    def save(self, path):
        torch.save(self.net.state_dict(), path)

    def load(self, path):
        self.net.load_state_dict(torch.load(path, map_location=self.device))
        self.target.load_state_dict(self.net.state_dict())
