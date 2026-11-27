# The two formulas of PPO.
#   compute_advantages: generalized advantage estimation (GAE), how much better each
#                       action turned out than the critic expected
#   ppo_loss: the clipped actor loss + the critic loss - an entropy bonus

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical


def compute_advantages(rewards, values, dones, last_value, gamma, lam):
    # going backwards through the rollout
    n = len(rewards)
    advantages = np.zeros(n, dtype=np.float32)
    running = 0.0
    for t in range(n - 1, -1, -1):
        next_value = last_value
        if t < n - 1:
            next_value = values[t + 1]
        not_done = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * not_done - values[t]
        running = delta + gamma * lam * not_done * running
        advantages[t] = running
    returns = advantages + np.array(values, dtype=np.float32)
    return advantages, returns


def ppo_loss(net, obs, masks, actions, old_log_probs, advantages, returns,
             clip, value_coef, entropy_coef):
    logits, values = net(obs)
    dist = Categorical(logits=logits.masked_fill(~masks, -1e9))
    log_probs = dist.log_prob(actions)
    ratio = torch.exp(log_probs - old_log_probs)
    clipped = torch.clamp(ratio, 1 - clip, 1 + clip)
    actor_loss = -torch.min(ratio * advantages, clipped * advantages).mean()
    critic_loss = F.mse_loss(values, returns)
    entropy = dist.entropy().mean()
    return actor_loss + value_coef * critic_loss - entropy_coef * entropy
