# Learning to Defend: Reinforcement Learning for Wall and Tower Placement

A tower defense game written from scratch, where agents learn **where to build** walls
and towers to stop waves of enemies, using only the reward of the game. Three
reinforcement learning methods are compared with a hand written strategy and with
human players:

1. **Approximate Q-learning**: a linear model over features we designed
2. **DQN**: a fully convolutional network that looks at the whole board
3. **PPO**: an actor-critic network with the same input

| PPO (learned) | greedy strategy (hand written) |
|---|---|
| ![ppo](results/ppo_open.gif) | ![greedy](results/greedy_open.gif) |

*Results: see [Results](#results).*

## Contents

1. [Installation](#installation)
2. [Quick start](#quick-start)
3. [The game](#the-game)
4. [The agents](#the-agents)
5. [How the experiments were run](#how-the-experiments-were-run)
6. [Results](#results)
7. [Project structure](#project-structure)
8. [Team](#team)
9. [Tests](#tests)
10. [References](#references)

## Installation

Tested with Python 3.12 on Windows 11. No GPU needed.

```
pip install -r requirements.txt
```

## Quick start

Play it yourself:

```
python human_play.py --map open --name your_name
```

Left click = wall (1 gold), right click = tower (4 gold), space = start the wave.
During a wave: up / down arrow = faster / slower, P = pause. Your result is saved in
`results/human_scores.csv`.

Watch an agent:

```
python play.py --agent greedy --map rocks
python play.py --agent ppo --map open
python play.py --agent dqn --map random --games 3
```

Train and test:

```
python train.py --agent ppo --map open --episodes 3000
python train.py --agent dqn --map random --episodes 6000 --extra-tests unseen
python evaluate.py --agent greedy --maps open rocks unseen random
python heatmaps.py --agent ppo --map open
python run_experiments.py        # every experiment with 3 seeds (several hours)
python summarize.py              # results table and charts
python -m unittest -v
```

## The game

- A 9 × 12 grid with rocks. Enemies come in at the spawn (S) and always walk the
  **shortest path** to the base (B), found with breadth-first search.
- Before every wave the agent spends gold, one action at a time:

| action | cost | what it does |
|---|---|---|
| wall | 1 | blocks a cell, so the enemies walk around it |
| tower | 4 | blocks a cell too, and shoots one enemy within ~2 cells every tick |
| start the wave | – | the enemies come |

- A placement that would cut the enemies off from the base is not allowed.
- 8 waves, three enemy types. Enemies get 15% more health with every wave.

| enemy | health | speed | lives it costs |
|---|---|---|---|
| runner | 4 | 1 cell per tick | 1 |
| soldier | 10 | 1 cell per 2 ticks | 1 |
| tank | 30 | 1 cell per 3 ticks | 2 |

- 10 lives. Start with 12 gold, +7 after every wave.
- Reward: **+1 per enemy killed, −2 per life lost**. The best possible score is 118
  (every enemy killed). The game is won by surviving all 8 waves.
- Towers shoot the enemy in range that is closest to the base.

**Maps:** `open` (empty), `rocks`, `unseen` (only used for testing), and `random`
(new rocks, spawn and base every game).

The actions are numbers: a wall on cell i is action i, a tower on cell i is action
108 + i, and starting the wave is action 216. That is 217 actions, most of them
illegal at any moment, so every agent gets a mask of the legal ones.
