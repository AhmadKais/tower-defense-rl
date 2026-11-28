# Learning from a teacher (the greedy agent) before RL, like AlphaGo learned from
# human games first. The PPO actor is trained to pick the teacher's moves, then normal
# PPO training goes on from there. The better version (with DAgger rounds) also:
#   - lets the student play while the teacher says what it would do on those boards,
#     so it learns to get out of situations the teacher never gets into
#   - trains the critic too, so PPO starts with a sane critic
#   - keeps a small copying loss (TeacherLoss) in the first half of PPO training

import random

import numpy as np
import torch
from torch.distributions import Categorical

from agents.baselines import GreedyAgent


def teacher_games(agent, env, teacher, games, student=None):
    # every (board, legal moves, teacher's move, return); the student plays if given
    data = {"obs": [], "masks": [], "actions": [], "returns": []}
    for game in range(games):
        obs = env.reset()
        done = False
        rewards = []
        while not done:
            action = teacher.act(env, obs)
            data["obs"].append(obs)
            data["masks"].append(env.legal_mask())
            data["actions"].append(action)
            if student is not None:
                action = student.act(env, obs)
            obs, reward, done, info = env.step(action)
            rewards.append(reward * agent.reward_scale)
        returns = []
        total = 0.0
        for i in range(len(rewards) - 1, -1, -1):
            total = rewards[i] + agent.gamma * total
            returns.insert(0, total)
        data["returns"].extend(returns)
    return data


def as_tensors(agent, data):
    obs = torch.tensor(np.array(data["obs"]), device=agent.device)
    legal = torch.tensor(np.array(data["masks"]), device=agent.device)
    moves = torch.tensor(data["actions"], device=agent.device)
    returns = torch.tensor(data["returns"], dtype=torch.float32, device=agent.device)
    return obs, legal, moves, returns


def copy_loss(agent, obs, legal, moves, returns, value_coef):
    logits, value = agent.net(obs)
    dist = Categorical(logits=logits.masked_fill(~legal, -1e9))
    loss = -dist.log_prob(moves).mean()
    if value_coef > 0:
        loss = loss + value_coef * ((value - returns) ** 2).mean()
    return loss


def copy_teacher(agent, data, epochs=20, batch_size=128, value_coef=0.0):
    obs, legal, moves, returns = as_tensors(agent, data)
    n = len(data["actions"])
    for epoch in range(epochs):
        order = torch.randperm(n)
        total = 0.0
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            loss = copy_loss(agent, obs[idx], legal[idx], moves[idx], returns[idx], value_coef)
            agent.optimizer.zero_grad()
            loss.backward()
            agent.optimizer.step()
            total += loss.item() * len(idx)
        print(f"copying the teacher: epoch {epoch + 1}, loss {total / n:.3f}", flush=True)


class TeacherLoss:
    # added to the PPO loss: weight * copying loss, fading to 0 after fade_episodes
    def __init__(self, agent, data, weight, fade_episodes, batch_size=128):
        self.agent = agent
        self.tensors = as_tensors(agent, data)
        self.n = len(data["actions"])
        self.weight = weight
        self.fade_episodes = fade_episodes
        self.batch_size = batch_size

    def __call__(self):
        left = 1.0 - self.agent.episodes / self.fade_episodes
        if left <= 0:
            return 0.0
        idx = torch.tensor(random.sample(range(self.n), min(self.batch_size, self.n)))
        obs, legal, moves, returns = self.tensors
        loss = copy_loss(self.agent, obs[idx], legal[idx], moves[idx], returns[idx], 0.0)
        return self.weight * left * loss


def learn_from_teacher(agent, env, teacher, games):
    data = teacher_games(agent, env, teacher, games)
    print(f"the teacher played {games} games, {len(data['actions'])} moves", flush=True)
    copy_teacher(agent, data)


def learn_better_from_teacher(agent, env, teacher, games, rounds, fade_episodes):
    data = teacher_games(agent, env, teacher, games)
    copy_teacher(agent, data, value_coef=0.5)
    for i in range(rounds):
        more = teacher_games(agent, env, teacher, games // 2, student=agent)
        for key in data:
            data[key].extend(more[key])
        print(f"DAgger round {i + 1}: {len(data['actions'])} moves", flush=True)
        copy_teacher(agent, data, epochs=10, value_coef=0.5)
    agent.extra_loss = TeacherLoss(agent, data, 0.5, fade_episodes)


def start_from_teacher(agent, env, games, dagger_rounds, episodes):
    if dagger_rounds > 0:
        learn_better_from_teacher(agent, env, GreedyAgent(), games, dagger_rounds,
                                  episodes // 2)
    else:
        learn_from_teacher(agent, env, GreedyAgent(), games)
