# Design: learning to defend with walls and towers

## The question

Can a reinforcement learning agent learn *where to build* in a tower defense game,
better than a hand written strategy, and can it use what it learned on maps it has
never seen?

## The game

- A 9 × 12 grid with rocks. Enemies come in at the spawn (S) and walk the **shortest
  path** to the base (B).
- Before every wave the agent spends gold, one action at a time:
  - **wall** (1 gold): blocks a cell, so the enemies have to walk around it
  - **tower** (4 gold): blocks a cell too, and shoots one enemy in range every tick
  - **start the wave**
- A placement that cuts the enemies off completely is not allowed.
- 8 waves of three enemy types: runners (fast, weak), soldiers, tanks (slow, strong,
  cost 2 lives). Enemies get 15% more health every wave.
- 10 lives. Start with 12 gold, +7 after every wave.
- Reward: +1 per kill, −2 per life lost. A game is won by surviving all 8 waves.

The interesting part: walls do nothing on their own, towers do little on their own,
but walls that make the enemies walk past the towers again and again ("mazing") are
very strong. A one-step greedy strategy can't plan this.

## The agents

| agent | type | what it sees |
|---|---|---|
| random | baseline | – |
| greedy | baseline, hand written | picks the placement that adds the most tower shots per gold |
| approximate Q-learning | value based RL, linear | hand made features of each placement |
| DQN | value based RL, deep | the whole board as 14 grids, a fully convolutional network |
| PPO | policy based RL, deep | the same grids, actor-critic network |

The DQN and PPO networks are **fully convolutional**: they output one value per cell,
so the same network works on any map, which makes generalization possible.

## Experiments

1. **Fixed map** (open): can RL beat greedy where greedy loses?
2. **Random maps**: train on a new random map every game.
3. **Generalization**: test the random-map agents on the `unseen` map and compare with
   training on that map directly.
4. **Ablations**: no path grid, no coverage grid, no double DQN.
5. **Human players**: each of us plays `human_play.py`, to compare with the agents.
6. **What did they learn?** Heat maps of where each agent builds.

Every experiment: 3 seeds, 100 test games, mean ± std.

## Who does what

| member | part | files |
|---|---|---|
| 1 | the game, baselines, human play, visualizations | `td/`, `agents/baselines.py`, `human_play.py`, `play.py` |
| 2 | value based RL: approximate Q-learning and DQN | `agents/effects.py`, `agents/features.py`, `agents/approx_q.py`, `agents/dqn.py`, `agents/replay_buffer.py`, `agents/networks.py` |
| 3 | policy based RL: PPO, experiments and analysis | `agents/ppo.py`, `agents/ppo_math.py`, `run_experiments.py`, `summarize.py`, `charts.py`, `heatmaps.py`, `learning_check.py` |

Everyone should be able to explain the game rules and the main results.
