# The neural networks for DQN and PPO (PyTorch).
#
# Both are fully convolutional: they give one output for every cell (a wall value and
# a tower value), so the same weights work on any map. Dilated convolutions let a
# cell "see" 15 cells far, and an average over the whole board gives every cell a
# summary of the game (gold, wave, ...). That summary also gives the "start wave"
# output, and for PPO the value of the state.

import torch
import torch.nn as nn
import torch.nn.functional as F


class Trunk(nn.Module):
    def __init__(self, channels, width=64):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, width, 3, padding=1)
        self.conv2 = nn.Conv2d(width, width, 3, padding=2, dilation=2)
        self.conv3 = nn.Conv2d(width, width, 3, padding=4, dilation=4)
        self.board = nn.Linear(width, width)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        summary = x.mean(dim=(2, 3))  # one vector for the whole board
        extra = self.board(summary).unsqueeze(2).unsqueeze(3)
        x = F.relu(x + extra)         # every cell gets the board summary added
        return x, x.mean(dim=(2, 3))


def all_actions(cell_out, start_out):
    # (batch, 2, h, w) and (batch, 1) -> (batch, 2*h*w + 1), in the order of the
    # game's actions: walls on every cell, towers on every cell, start the wave
    return torch.cat([cell_out.flatten(1), start_out], dim=1)


class QNetwork(nn.Module):
    def __init__(self, channels, width=64):
        super().__init__()
        self.trunk = Trunk(channels, width)
        self.cells = nn.Conv2d(width, 2, 1)
        self.start = nn.Linear(width, 1)

    def forward(self, x):
        features, summary = self.trunk(x)
        return all_actions(self.cells(features), self.start(summary))


class ActorCritic(nn.Module):
    def __init__(self, channels, width=64):
        super().__init__()
        self.trunk = Trunk(channels, width)
        self.cells = nn.Conv2d(width, 2, 1)
        self.start = nn.Linear(width, 1)
        self.value = nn.Linear(width, 1)

    def forward(self, x):
        # returns the action scores (logits) and the value of the state
        features, summary = self.trunk(x)
        logits = all_actions(self.cells(features), self.start(summary))
        return logits, self.value(summary).squeeze(1)


def pick_device():
    # the graphics card if there is one, otherwise the processor
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
