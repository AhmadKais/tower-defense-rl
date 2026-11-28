# Learning from a teacher before reinforcement learning (behaviour cloning).
# The teacher (the greedy agent) plays some games, and the PPO actor is trained to
# pick the same moves, like a classifier. Then normal PPO training goes on from there,
# so it starts as good as the teacher instead of from random moves.
# AlphaGo did the same with human games before playing against itself.

import numpy as np
import torch
from torch.distributions import Categorical


def teacher_games(env, teacher, games):
    # play `games` games with the teacher and keep every (board, legal moves, move)
    observations = []
    masks = []
    actions = []
    for game in range(games):
        obs = env.reset()
        done = False
        while not done:
            action = teacher.act(env, obs)
            observations.append(obs)
            masks.append(env.legal_mask())
            actions.append(action)
            obs, reward, done, info = env.step(action)
    return observations, masks, actions


def copy_teacher(agent, observations, masks, actions, epochs=20, batch_size=128):
    # train the actor to give the teacher's move a high probability
    obs = torch.tensor(np.array(observations), device=agent.device)
    legal = torch.tensor(np.array(masks), device=agent.device)
    moves = torch.tensor(actions, device=agent.device)
    n = len(actions)
    for epoch in range(epochs):
        order = torch.randperm(n)
        total = 0.0
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            logits, value = agent.net(obs[idx])
            dist = Categorical(logits=logits.masked_fill(~legal[idx], -1e9))
            loss = -dist.log_prob(moves[idx]).mean()
            agent.optimizer.zero_grad()
            loss.backward()
            agent.optimizer.step()
            total += loss.item() * len(idx)
        print(f"copying the teacher: epoch {epoch + 1}, loss {total / n:.3f}", flush=True)


def learn_from_teacher(agent, env, teacher, games):
    observations, masks, actions = teacher_games(env, teacher, games)
    print(f"the teacher played {games} games, {len(actions)} moves", flush=True)
    copy_teacher(agent, observations, masks, actions)
