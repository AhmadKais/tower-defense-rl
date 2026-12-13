# The two formulas of PPO.
#   compute_advantages: generalized advantage estimation (GAE), how much better each
#                       action turned out than the critic expected
#   ppo_loss: the actor loss + a KL penalty that keeps the new policy close to the
#             old one (the trust region of Lesson 8) + the critic loss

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


def ppo_loss(net, obs, masks, actions, old_log_probs, old_logits, advantages, returns,
             kl_coef, value_coef):
    # Lesson 8, "Increasing robustness with trust regions": maximise J(theta) - eta * KL(old || new).
    # The rollout was played by the old policy, so the actor term is weighted by the
    # importance sampling ratio pi_new / pi_old (Lesson 5).
    logits, values = net(obs)
    logits = logits.masked_fill(~masks, -1e9)
    log_probs = Categorical(logits=logits).log_prob(actions)
    ratio = torch.exp(log_probs - old_log_probs)
    actor_loss = -(ratio * advantages).mean()
    # KL(pi_old || pi_new) over all legal actions, averaged over the states
    old_log_pi = torch.log_softmax(old_logits, dim=1)
    new_log_pi = torch.log_softmax(logits, dim=1)
    kl = (old_log_pi.exp() * (old_log_pi - new_log_pi)).masked_fill(~masks, 0.0).sum(1).mean()
    # the critic: squared error to the lambda-return (Lessons 4 and 8)
    critic_loss = F.mse_loss(values, returns)
    return actor_loss + kl_coef * kl + value_coef * critic_loss
