# Learning to Defend: Reinforcement Learning for Wall and Tower Placement

A tower defense game written from scratch, where agents learn **where to build** walls
and towers to stop waves of enemies, using only the reward of the game. We compare
three model-free reinforcement learning methods, a model-based planner and learning
from a teacher with a hand written strategy (and you can play it yourself):

1. **Approximate Q-learning**: a linear model over features we designed
2. **DQN**: a fully convolutional network that looks at the whole board
3. **PPO**: an actor-critic network with the same input
4. **Planner**: PPO plus look-ahead, it tries its best moves in a copy of the game
   before choosing (the idea behind AlphaZero, in a small form)
5. **Learning from a teacher**: behaviour cloning and DAgger, then PPO (the AlphaGo
   recipe: first imitation, then reinforcement learning)

| PPO (learned) | greedy strategy (hand written) |
|---|---|
| ![ppo](results/ppo_open.gif) | ![greedy](results/greedy_open.gif) |

*Left: PPO, trained only on random maps, wins the open map it never saw (score 118
of 118). Right: the greedy strategy loses the same map in wave 6.*

## Main findings

The question behind the project: **can RL learn to adapt, or does it only memorize?**

| setting | greedy (hand written) | best learned agent |
|---|---|---|
| one fixed map, fixed waves | 0% wins | DQN and PPO: 100% on 2 of 3 seeds (a memorized perfect build) |
| a new random map every game | 14% | PPO: **51%**, planner on PPO: **79%** |
| hard mode: new map *and* new enemies every game (300 test games) | 16% | PPO alone: 19% (a tie); planner on PPO: **30%** |

- With fixed waves the networks find perfect defenses that the hand written rule
  never finds, and PPO trained on random maps carries its strategy to new maps.
- When the enemies change every game, RL from scratch never beat the simple rule.
  Copying the rule first (DAgger) and then training with PPO got to its level, and
  look-ahead with the game rules on top clearly beats it.
- We found and fixed a bug where our planner could see the future waves; it had
  made the planner look 6 points better than it is (result 8c).

## Contents

1. [Installation](#installation)
2. [Quick start](#quick-start)
3. [The game](#the-game)
4. [The algorithms](#the-algorithms)
5. [How the experiments were run](#how-the-experiments-were-run)
6. [Results](#results)
7. [What we would do next](#what-we-would-do-next)
8. [Project structure](#project-structure)
9. [Team](#team)
10. [Tests](#tests)
11. [References](#references)

## Installation

Tested with Python 3.12 on Windows 11. No GPU needed (one is used if there is one).

```
git clone https://github.com/AhmadKais/tower-defense-rl.git
cd tower-defense-rl
pip install -r requirements.txt
```

The trained models of every experiment are in `models/experiments/`, so everything
below works without training first.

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
python play.py --agent ppo --model models/experiments/ppo_random_seed0.pt --map random --thoughts
python play.py --agent planner --model models/experiments/ppo_random_seed0.pt --map random
```

`--thoughts` shows **what the agent thinks** before every move: its 10 favourite moves
are coloured on the board (blue = tower, orange = wall, the number = how much it likes
it, 100 = its choice), and the yellow ring is the move it makes. T turns it on and off.

![what DQN thinks](results/thoughts_dqn.png)

Play with a coach, a trained PPO agent that shows where it would build:

```
python human_play.py --map open --coach models/experiments/ppo_random_seed0.pt
```

Hard mode, a new random mix of enemies every game: add `--random-waves` to any of
these commands. Watch the best hard mode agent (result 8c), or train your own:

```
python play.py --agent planner --model models/experiments/ppo_random_dagger_seed0.pt --see-waves --map random
python train.py --agent ppo --map random --episodes 10000 --see-waves --imitate 1000 --dagger 3 --name my_agent
python evaluate.py --agent planner --model models/my_agent.pt --maps random open unseen --see-waves
```

Train and test:

```
python train.py --agent ppo --map open --episodes 3000
python train.py --agent dqn --map random --episodes 6000 --extra-tests unseen
python evaluate.py --agent greedy --maps open rocks unseen random
python heatmaps.py --agent ppo --map open
python run_experiments.py        # every experiment with 3 seeds (many hours)
python summarize.py              # results table and charts
python -m unittest -v
```

## The game

### Rules

- A 9 × 12 grid with rocks. Enemies come in at the spawn (S) and always walk the
  **shortest path** to the base (B), found with breadth-first search.
- Before every wave the player spends gold, one action at a time:

| action | cost | what it does |
|---|---|---|
| wall | 1 | blocks a cell, so the enemies walk around it |
| tower | 4 | blocks a cell too, and shoots one enemy within ~2 cells every tick (1 damage) |
| start the wave | – | the enemies come |

- A placement that would cut the enemies off from the base is not allowed.
- 8 waves, three enemy types. Enemies get 15% more health with every wave.

| enemy | health | speed | lives it costs |
|---|---|---|---|
| runner | 4 | 1 cell per tick | 1 |
| soldier | 10 | 1 cell per 2 ticks | 1 |
| tank | 30 | 1 cell per 3 ticks | 2 |

- 10 lives. Start with 12 gold, +7 after every wave.
- Reward: **+1 per enemy killed, −2 per life lost**. With the fixed waves the best
  possible score is 118 (every enemy killed). The game is won by surviving all 8 waves.
- Towers shoot the enemy in range that is closest to the base. A wave is played tick
  by tick: new enemies come in every 2 ticks, every tower shoots, then the enemies move.

**Why it is hard.** A tower on its own does little and a wall on its own does nothing.
What is strong is *mazing*: walls that force the enemies to walk a long way past the
same towers, again and again. The value of a wall depends on where the towers are and
the other way round, and it only shows when the wave comes, many moves later. A rule
that looks one placement ahead (our greedy baseline) cannot plan this.

### Maps

`open` (empty), `rocks`, `unseen` (spawn and base in opposite corners, only used for
testing), and `random`: new rocks (12% of the cells), the spawn somewhere on the left
edge and the base somewhere on the right edge, every game.

### Hard mode: random waves

With `--random-waves` the 8 waves are drawn again for every game. Each random wave
gets a danger budget equal to the fixed wave with the same number (× 1.7), and spends
it on one or two random enemy types (danger of one enemy = health / ticks per step ×
lives it costs). So the waves are about as hard as the fixed ones, but the mix is
different every game: one game is a flood of runners, the next one mostly tanks.
Like a human player, the agent is only told the mix of the **next** wave. With
`--see-waves` it also gets a preview: how dangerous all the remaining waves are
together, per enemy type, but not which wave brings what.

With fixed waves, a perfect score on one map means the agent found one good build
and repeats it: memorizing. Hard mode tests whether it can adapt.

### The game as an RL problem

| | |
|---|---|
| state | the board (rocks, walls, towers, spawn, base), gold, lives, the wave number and the mix of the next wave |
| actions | 217 numbers: wall on cell i (0–107), tower on cell i (108–215), start the wave (216). Most are illegal at any moment (occupied, no gold, would cut the path), so every agent gets a **mask** of the legal ones |
| reward | 0 for a placement; when a wave is played: kills − 2 × lives lost |
| episode | ends after wave 8 or when the lives reach 0; about 20 actions for greedy, more for an agent that builds many walls |
| transitions | deterministic with fixed waves; with random waves the future waves are unknown |

The environment has the usual `reset()` / `step(action)` interface (`td/env.py`).

## The algorithms

All agents see the same game and get the same mask of legal actions. An illegal
action is never chosen: the value networks give it −∞, the policy network gives it
probability 0.

| agent | type | what it learns from |
|---|---|---|
| random | baseline | nothing, picks a legal action at random |
| greedy | baseline, hand written | builds where a tower covers the most of the path per gold, then starts the wave |
| approximate Q-learning | value based RL, linear | Q(s, a) = w · f(s, a), with features we designed |
| DQN | value based RL, deep | a convolutional network on the whole board, replay buffer, target network, double DQN |
| PPO | policy based RL, deep | an actor-critic network with the same body as DQN, clipped updates, GAE |
| planner | model-based planning | before every move: copy the game, try PPO's 3 favourite moves, let PPO play each copy to the end, keep the move with the most reward |
| imitation + PPO | learning from a teacher, then RL | first copy greedy (behaviour cloning, DAgger), then PPO |

### Greedy (the hand written baseline)

The **exposure** of a board is the number of tower shots an enemy takes on its way:
for every cell of the enemy path, count the towers that reach it, and add them up.
Greedy tries every legal placement, computes how much it would raise the exposure
(a wall can raise it by making the path longer past the towers), divides by the cost,
and takes the best one. When nothing it can buy raises the exposure, it starts the
wave (`agents/baselines.py`). It is a strong rule, but it only looks one placement
ahead, and it never builds a wall that pays off only after the next tower.

### Approximate Q-learning

The Q-value is a weighted sum of features of the state and the action:

```math
Q(s, a) = \sum_i w_i \, f_i(s, a)
```

After every step the weights move towards the Q-learning target:

```math
\delta = r + \gamma \max_{a'} Q(s', a') - Q(s, a), \qquad w_i \leftarrow w_i + \alpha \, \delta \, f_i(s, a)
```

| feature | for | meaning |
|---|---|---|
| wall, tower | placements | which kind of placement it is |
| shots-gain | placements | how much the exposure grows, per gold |
| ready-gain | placements | how much more of the next wave the towers could kill, per gold |
| path-gain | placements | how many cells longer the enemy path gets |
| cell-coverage | placements | how many towers already reach this cell |
| start, start-ready, start-shots | start the wave | how ready the defense is now |

α = 0.05, γ = 0.95, ε-greedy exploration from 1 to 0.05 (`agents/features.py`,
`agents/approx_q.py`). The features are designed to describe the choice a player makes
every move: build more, or is the defense ready?

### The network (DQN and PPO)

**Input:** 14 grids of 9 × 12 (17 with `--see-waves`):

| grids | content |
|---|---|
| rocks, walls, towers, spawn, base | the board |
| path | the cells of the current enemy path |
| coverage | how many towers reach each cell |
| distance | the walking distance of each cell to the base |
| gold, wave, lives | one number copied into every cell |
| runners, soldiers, tanks | the mix of the next wave |
| (with `--see-waves`) 3 more | the danger of *all* waves still to come, one per enemy type |

**Body:** three 3 × 3 convolutions with 64 channels, the second and the third dilated
(2 and 4), so each cell sees most of the board. Then the average over the whole board
goes through a linear layer and is added back to every cell, so every cell also knows
"the whole picture" (gold, wave, how the board looks).

**Heads:** a 1 × 1 convolution gives two numbers per cell, "wall here" and "tower
here", and a linear layer on the board average gives "start the wave" (and for PPO,
the value of the state). Because the network is **fully convolutional**, the same
weights work on any map, which is what makes generalization to new maps possible.
(`agents/networks.py`)

### DQN

DQN learns Q(s, a) with the network above. It plays with ε-greedy (ε from 1 to 0.05
over the first 60% of training), stores every step in a **replay buffer** of 20,000
steps, and after every step trains on a random batch of 64 old steps. Random batches
break the correlation between steps that follow each other.

The target uses a second network, the **target network**, a copy that is updated
only every 500 steps, so the target does not move with every update. With **double
DQN** the online network picks the best next action and the target network scores it,
which reduces the overestimation of a plain max:

```math
y = r + \gamma \, Q_{\text{target}}\big(s', \arg\max_{a' \text{ legal}} Q(s', a')\big), \qquad \text{loss} = \text{Huber}\big(Q(s, a) - y\big)
```

The max is only over legal actions in s' (the mask is stored in the buffer). Learning
rate 3e-4, γ = 0.99, rewards × 0.1, gradients clipped at 10 (`agents/dqn.py`,
`agents/replay_buffer.py`).

### PPO

PPO learns a **policy** π(a | s) (the actor: a softmax over the legal actions) and a
**value** V(s) (the critic: how much reward is still to come), with one network and two
heads. It plays 1,024 steps with its current policy, then learns from them:

1. **Advantages with GAE.** How much better each action turned out than the critic
   expected, mixing short and long views with λ = 0.95:

```math
\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t), \qquad A_t = \delta_t + \gamma \lambda A_{t+1}
```

2. **The clipped objective.** The actor is pushed towards actions with A > 0 and away
   from actions with A < 0, but the ratio between the new and the old policy may only
   move by ±20% per update, so one bad batch cannot destroy the policy:

```math
\rho_t = \frac{\pi_{\text{new}}(a_t | s_t)}{\pi_{\text{old}}(a_t | s_t)}, \qquad
L = -\min\big(\rho_t A_t, \ \text{clip}(\rho_t, 0.8, 1.2) \, A_t\big) + 0.5 \, (V(s_t) - R_t)^2 - 0.01 \, H(\pi)
```

The last term is an entropy bonus, which keeps the policy from becoming sure of itself
too early. 4 epochs over each rollout in batches of 128, learning rate 3e-4, γ = 0.99,
gradients clipped at 0.5 (`agents/ppo.py`, `agents/ppo_math.py`).

### The planner (look-ahead with the game as a model)

PPO and DQN are **model-free**: they never use the rules of the game, only the
rewards. But we *have* the rules, so we can look ahead. Before every move the planner:

1. takes the 3 moves the trained PPO policy likes most,
2. for each one, copies the game, makes the move in the copy, and lets PPO play the
   copy to the end (a *rollout*),
3. makes the move whose copy ended with the most reward.

This is *rollout policy improvement* (Tesauro and Galperin, 1996): the planner is
never worse than PPO at choosing between those moves, as far as the copies are right.
It is the same split as in AlphaZero, in a small form: a learned policy suggests moves
and a search with the real rules checks them. The price is time: about 75 games in its
head per real game (about 15 seconds instead of 0.2).

**What the planner may know.** With random waves a player only sees the next wave.
So in its copies the planner keeps the real next wave and draws new random waves for
the rest (one new draw per move). It does not use the `--see-waves` preview to draw
them; doing that would be a fair way to make it stronger. An earlier version used the real future waves by
mistake; result 8c shows how much that changed (`agents/planner.py`, and
`tests/test_planning.py` checks it).

### Learning from a teacher (imitation, then RL)

In hard mode PPO from scratch never got better than greedy. So, as AlphaGo first
learned from human games, the agent first copies a teacher (greedy), then PPO improves
it (`agents/imitation.py`):

- **Behaviour cloning** (`--imitate 1000`): greedy plays 1,000 games, and the actor is
  trained to pick the same moves (cross-entropy over the legal moves, 20 epochs).
- **DAgger** (`--dagger 3`, Ross et al., 2011): plain copying only sees boards from
  the teacher's own games, so after one mistake the student is somewhere it has never
  seen. In DAgger the *student* plays 500 games (half of `--imitate`), the teacher says what it would do on
  every board the student reaches, these are added to the data, and the student is
  trained again. 3 rounds.
- **The critic is trained too** while copying, on the discounted rewards of those
  games, so PPO does not start with a random critic.
- **A copying loss that fades:** during the first half of PPO training (`--fade 0.5`)
  0.5 × the copying loss is added to the PPO loss, going down to 0, so the first PPO
  updates cannot throw the copy away.
- **Expert iteration** (`--teacher <model>`, Anthony et al., 2017): the teacher is
  the planner on top of a trained agent instead of greedy, the AlphaZero loop.

## How the experiments were run

- Every experiment was trained with **3 seeds** (0, 1, 2). The numbers are the
  mean ± standard deviation over the seeds, with the single seeds in brackets.
- Every trained agent was tested on **100 games** with no random moves and seed 1000,
  so the test games were never seen in training. On a fixed map the game is
  deterministic, so a test there is really "does it win or not". On random maps the
  100 test games are 100 different maps.
- Training length: 3,000 games on a fixed map, 10,000 on random maps (1,000 for
  approximate Q-learning, which stops improving long before).
- **How much a result can move by chance:** with 100 test games a win rate has a
  standard error of about 4 points (for win rates around 15 to 30%). So a difference of
  less than about 10 points between two agents is not evidence of anything, and
  we say so where it happens. The most important hard mode numbers were tested again on
  300 games (standard error about 2.5 points).
- Everything ran on a laptop CPU, 3 trainings at a time. One DQN run on random maps
  took about 6 hours, one PPO run about 35 minutes.
- The list of every experiment and its settings is in `experiment_list.py`, and every
  test result is in `results/evaluations.json` and `results/experiments/`.

```
python run_experiments.py    # every training run, skips the ones already done
python run_evaluations.py    # every test in results/evaluations.json (planner, 300 games)
python summarize.py          # the tables and the charts below
```

## Results

### 1. One fixed map: the open map

| agent | wins | score (max 118) | waves survived |
|---|---|---|---|
| random | 0% | −25 | 2.2 |
| greedy | 0% | 51 | 6 |
| approximate Q-learning | 0% ± 0 | 22 ± 24 | 5 |
| DQN | 67% ± 58 | 108 ± 17 | 8 |
| PPO | 67% ± 58 | 94 ± 37 | 7 |

Both networks found a perfect defense on 2 of the 3 seeds (score 118: every enemy
killed, no life lost). The third DQN seed survived all the waves but lost lives (89),
and the third PPO seed got stuck at the greedy level (52). Approximate Q-learning
stays below greedy: a weighted sum of features cannot express "build a corridor".

A fixed map with fixed waves is the same game every time, so a perfect score here means
the agent found **one** perfect build and repeats it: memorizing, not adapting. That is
why the next results change the map (result 2) and the enemies (results 6 to 9) in
every game.

![open map](results/open_map.png)

**What they learned:** greedy puts each tower where it covers the most path, and the
enemies walk past them once. PPO and DQN put a line of towers next to the spawn that
works like a wall: the enemies have to walk down and back up along it, past the same
towers twice.

| greedy | PPO | DQN |
|---|---|---|
| ![](results/heatmap_greedy_open.png) | ![](results/heatmap_ppo_open.png) | ![](results/heatmap_dqn_open.png) |

### 2. Generalization: a new random map every game

| agent | wins on 100 new random maps | score | wins on the open map | wins on the unseen map |
|---|---|---|---|---|
| greedy | 14% | 69 | 0% | 0% |
| approximate Q-learning | 0% ± 0 | 12 ± 7 | 0% | 0% |
| DQN | 18% ± 11 | 51 ± 10 | 1 of 3 seeds | 1 of 3 seeds |
| **PPO** | **51% ± 7** | **83 ± 3** | **all 3 seeds** | 1 of 3 seeds |

This is the main result. PPO trained on random maps wins more than **3 times as often
as greedy** on maps it has never seen, and wins the open map with every seed although
it never trained on it. DQN learns much more slowly here (see the chart): a little
better than greedy in wins, worse in score.

The "unseen" map (spawn and base in opposite corners) is the hardest case: only one
seed of each network wins it. We kept this map as it was on purpose, because changing
it after seeing the results would mean tuning the test to the agents.

![random maps](results/random_maps.png)

### 3. Trained directly on the unseen map

| agent | wins | score |
|---|---|---|
| greedy | 0% | 47 |
| DQN | **100% ± 0** | **118 ± 0** |
| PPO | 0% ± 0 | 71 ± 16 |

A surprise: on this map DQN found the perfect defense with all 3 seeds, and PPO with
none. Our guess is that PPO's policy becomes sure of itself too early here and stops
exploring, while DQN keeps 5% random moves and its replay buffer keeps the rare good
games. So neither method is better everywhere.

![](results/dqn_unseen.gif)

### 4. Ablations (open map)

| change | wins | score | compare with |
|---|---|---|---|
| PPO, path and distance layers hidden | 100% ± 0 | 111 ± 12 | PPO: 67% |
| PPO, coverage layer hidden | 100% ± 0 | 110 ± 9 | PPO: 67% |
| DQN without double DQN | 100% ± 0 | 118 ± 0 | DQN: 67% |
| DQN with a small network (32 channels, a step every 2 moves) | 0% ± 0 | 60 ± 21 | DQN: 67% |

- Hiding the path or the coverage did **not** hurt PPO: the network works them out
  from the walls and towers by itself. With 3 seeds, 100% against 67% is one seed,
  not a real gain.
- Double DQN did not help here; plain DQN won with all 3 seeds. The overestimation
  that double DQN fixes seems small in this game.
- **The network size matters a lot**: the smaller, faster DQN never won.

![ablations](results/ablations.png)

### 5. Planning: looking ahead with the game as a model

The planner uses the three PPO agents trained on random maps, without any extra
training. Same 100 new random maps as in result 2:

| agent | wins on 100 new random maps | score | wins on the open map | wins on the unseen map |
|---|---|---|---|---|
| greedy | 14% | 69 | 0% | 0% |
| PPO | 51% ± 7 | 83 ± 3 | all 3 seeds | 1 of 3 seeds |
| **planner (PPO + look-ahead)** | **79% ± 8** | **103 ± 3** | all 3 seeds | **2 of 3 seeds** |

Looking ahead raises the win rate from 51% to 79%, and every seed improved (53 → 87,
56 → 78, 43 → 71). PPO's policy is a good guide to which moves are worth trying, and
the simulation catches its mistakes. The price is time: the planner plays about 75
games in its head per real game, so one game takes about 15 seconds instead of 0.2.

This is the same split as in AlphaZero: a learned policy suggests moves, and search
with the real rules checks them. It only works because we have a perfect simulator of
our own game. The planner is never used for training here; using its better moves as
training targets for PPO (like AlphaZero does) is a natural next step.

### 6. Hard mode: random waves

With `--random-waves` every game gets a new mix of enemies (see the game section),
so the agent cannot learn one build by heart. 100 test games, 3 seeds:

| agent | open map wins | open map score | random maps wins | random maps score |
|---|---|---|---|---|
| greedy | **17%** | **93** | **14%** | **91** |
| DQN (3,000 games, open) | 10% ± 8 (8 / 19 / 3) | 80 | – | – |
| PPO (3,000 games, open) | 2% ± 3 (0 / 0 / 6) | 27 | – | – |
| PPO (10,000 games, random maps) | 2% ± 1 | 38 | 5% ± 2 (3 / 6 / 5) | 46 |
| planner (that PPO + look-ahead) | 9% ± 5 (5 / 14 / 9) | 56 | 10% ± 5 (6 / 16 / 9) | 64 |

This is a negative result, and we report it as one. With fixed waves PPO and DQN
win every game on the open map; with random waves none of them beats the simple
greedy rule on average. The best single seeds (DQN 19%, planner 16%) are within the
noise of greedy. The PPO trained on random maps and random waves won 0% on the
unseen map.

Why we think it happens:

- With fixed waves there is one right answer per map and the networks find it.
  With random waves the best build depends on the enemies, the reward is much
  noisier, and the same training budget is not enough.
- The agent only sees the next wave in its input. A good build has to be ready for
  waves it cannot see yet, which is what greedy's "cover as much path as possible"
  rule does well.
- The look-ahead helps a little (PPO 5% → planner 10% on random maps), but it only
  checks the moves that the weak PPO policy suggests, and it does not know the waves
  after the next one either (it imagines new random ones, see 8c).

Longer training, the whole list of waves in the input, or training PPO on the
planner's moves are the obvious next steps.

### 7. Making hard mode learnable

We tried two changes, each with the same training budget as in result 6.

**a) Show the agent all the waves to come** (`--see-waves`). Three more input grids
give the danger of all remaining waves, one per enemy type, with the extra health of
later waves included. Before, the agent only saw the next wave.

| agent | only the next wave | all the waves to come |
|---|---|---|
| PPO, open map | 2% ± 3, score 27 | 4% ± 3 (6 / 6 / 0), score 42 |
| DQN, open map | 10% ± 8, score 80 | 3% ± 1 (3 / 4 / 3), score 41 |
| PPO, random maps | 5% ± 2, score 46 | 7% ± 5 (4 / 13 / 4), score 47 |
| same PPO, tested on the open map | 2% ± 1, score 38 | 13% ± 10 (13 / 23 / 4), score 73 |

PPO improved a little, DQN got worse, and nothing beat greedy. More information alone
is not enough: the agent still has to find a decent defense from random moves, and with
waves that change every game the reward is too noisy for that.

**b) Learn from a teacher first** (`--see-waves --imitate 1000`, `agents/imitation.py`).
The greedy agent plays 1000 games and the PPO actor is trained to pick the same moves
(behaviour cloning, like AlphaGo first learned from human games). Then normal PPO
training goes on from there.

| agent | greedy | PPO right after copying | after PPO training |
|---|---|---|---|
| open map, 3000 games | 17%, score 93 | 17%, score 93 | **26% ± 3 (26 / 23 / 28), score 115** |
| random maps, 10000 games | 14%, score 91 | 7% ± 1, score 68 | 10% ± 2 (12 / 8 / 9), score 75 |
| same agent, tested on the open map | 17%, score 93 | – | **29% ± 2 (29 / 28 / 31), score 126** |
| same agent, tested on the unseen map | 9% | – | 6% ± 3 (3 / 9 / 6), score 59 |

On the open map the copy plays exactly like greedy, and reinforcement learning then
improves it with every seed, to 26% wins: **the first agent that beats greedy in hard
mode** (greedy wins 16% of the open map in a longer test of 300 games, and every seed
is above that). The agent trained on random maps also beats greedy on the open map (29%), but
not on new random maps: copying greedy across many different maps is harder (only 7%
right after copying, against greedy's 14%), and 10000 games of PPO raise that to 10%,
not above greedy.

So the teacher gives PPO a good starting point, and RL makes it better than its
teacher where the copy was good. This is the full AlphaGo recipe: first imitation,
then reinforcement learning (and in result 5, search on top).

### 8. Better copying, and the planner on top

**a) The planner on top of the agent from 7b.** No new training, only the look-ahead
of result 5 (`evaluate.py --agent planner --see-waves`):

| map | greedy | PPO from 7b | **PPO from 7b + planner** |
|---|---|---|---|
| new random maps | 14%, score 91 | 10% ± 2, score 75 | 18% ± 6 (25 / 14 / 16), score 97 |
| open map | 17%, score 93 | 29% ± 2, score 126 | **37% ± 8 (46 / 31 / 34), score 142** |
| unseen map | 9% | 6% ± 3, score 59 | 10% ± 2 (9 / 12 / 10), score 72 |

The look-ahead clearly helps on the open map (29% → 37%). On new random maps and on
the unseen map it is within the noise of greedy.

**b) Copying better** (`--imitate 1000 --dagger 3`). Three changes to 7b, together:

- *DAgger*: after the first copy the student plays 500 games, 3 times, and the teacher
  says what it would do on every board the student reaches. Plain copying only sees
  boards from the teacher's own games; one mistake and the student is somewhere it
  has never seen.
- The critic also learns the value of each board while copying, so PPO does not start
  with a random critic.
- A copying loss stays in the PPO loss and fades to 0 over the first half of training,
  so the first PPO updates cannot throw the copy away.

| agent | after copying | after PPO training |
|---|---|---|
| random maps, 7b (plain copy) | 7% ± 1, score 68 | 10% ± 2, score 75 |
| random maps, DAgger | 10% ± 3, score 70 | **19% ± 2 (20 / 17 / 19), score 83** |
| same agent, on the open map | – | **44% ± 19 (33 / 33 / 66), score 144** |
| same agent, on the unseen map | – | 9% ± 2 (7 / 11 / 9), score 80 |
| open map, 7b (plain copy) | 17%, score 93 | 26% ± 3, score 115 |
| open map, DAgger | 17%, score 93 | 17% ± 1 (18 / 17 / 17), score 94 |

Copying is a little better with DAgger (10% instead of 7% right after copying) and after
PPO training the agent wins 19% of new random maps against greedy's 14%. That looked
like a win over greedy, so we tested it again on 300 games: **19% ± 2 against 16%
for greedy, with a lower score (82 against 90)**. That is a tie, not a win. On the
open map it wins 44% (greedy 16%), but one seed (66%) carries most of it. It ties
greedy on the unseen map (8% against 9% on 300 games).

On the open map alone it did not work: all three seeds stayed exactly at greedy's
level. There the copy is already perfect, the copying loss holds PPO close to it for
1500 games, and by then the policy is too sure of itself to explore. The plain copy
of 7b, which is free to move away from greedy at once, is better there (26%). So the
extra help is useful when the copy is poor (many different maps) and gets in the way
when it is already good.

**c) The planner on top of the DAgger agent.** This is our headline hard mode result,
so it was tested on **300 games** per map and seed, and greedy and the DAgger agent
alone on the same 300 games:

| map | greedy | DAgger PPO | **planner on DAgger PPO** |
|---|---|---|---|
| new random maps | 16%, score 90 | 19% ± 2 (19 / 16 / 21), score 82 | **30% ± 1 (31 / 29 / 29), score 109** |
| open map | 16%, score 96 | 44% ± 19 (35 / 31 / 66), score 145 | **61% ± 4 (60 / 57 / 65), score 170** |
| unseen map | 9%, score 79 | 8% ± 1 (7 / 9 / 8), score 77 | 10% ± 0 (10 / 10 / 10), score 74 |

The planner nearly doubles greedy's wins on new random maps and almost quadruples
them on the open map, with every seed, well beyond the noise (about 2.5 points at 300
games). A better policy makes the look-ahead better too, because the planner only
tries the moves the policy likes most. On the unseen map nothing we tried beats
greedy: spawn and base in opposite corners give a long path that the agents never
learned to use.

**A bug we found and fixed.** The first version of the planner played its copies of
the game with the *real* future waves of that game, which a player cannot know (only
the next wave is shown). Now the planner keeps the next wave and draws new random
waves for the rest (`agents/planner.py`, and a test that checks it). On the same
games, knowing the future had been worth about 6 points:

| map | planner that saw the real future waves | honest planner |
|---|---|---|
| new random maps | 36% ± 3 (35 / 34 / 40), score 122 | 30% ± 1, score 109 |
| open map | 67% ± 2 (66 / 65 / 70), score 176 | 61% ± 4, score 170 |
| unseen map | 12% ± 1 (12 / 12 / 11), score 85 | 10% ± 0, score 74 |

Every planner number in this README comes from the honest planner. With fixed waves
(result 5) the waves are part of the rules, so there was nothing to hide there.

### 9. Two ideas that did not help

**a) A shorter copy loss** (`--fade 0.1`: only in the first 10% of PPO training, not
50%). The idea was to fix the open map, where the agent of 8b stayed at greedy's level.

| agent | copy loss in 50% of training (8b) | in 10% of training |
|---|---|---|
| open map | 17% ± 1, score 94 | 24% ± 13 (39 / 17 / 17), score 107 |
| random maps | 19% ± 2, score 83 | 17% ± 1 (16 / 18 / 17), score 82 |
| same agent, on the open map | 44% ± 19, score 144 | 49% ± 13 (35 / 50 / 61), score 153 |
| same agent, on the unseen map | 9% ± 2, score 80 | 9% ± 2 (8 / 11 / 9), score 78 |

On the open map one seed got away from greedy (39%), the other two did not. Everything
else is within the noise. The plain copy of 7b (26% on the open map) is still the best
way to start from greedy when the copy is already perfect.

**b) Expert iteration: learn from the planner instead of from greedy**
(`--imitate 400 --dagger 2 --teacher <model>`). This is the AlphaZero loop: the agent
copies the (honest) planner of 8c, PPO trains it further, and the planner on top of
the new agent should be stronger again. 100 test games:

| agent | new random maps | open map | unseen map |
|---|---|---|---|
| copy of the planner, before PPO | 17% ± 2 (19 / 16 / 17), score 76 | – | – |
| after PPO training | 17% ± 1 (17 / 17 / 18), score 76 | 37% ± 11 (33 / 29 / 49), score 134 | 3% ± 5 (0 / 9 / 0), score 13 |
| planner on top of it | 24% ± 1 (25 / 23 / 23), score 100 | 65% ± 1 (64 / 66 / 65), score 173 | 2% ± 1 (2 / 2 / 1), score 18 |
| for comparison: planner on 8b (300 games) | **30% ± 1, score 109** | **61% ± 4, score 170** | **10% ± 0, score 74** |

One round of the loop made things worse. Copying the planner starts higher than
copying greedy (17% against 10% right after copying), but the copy reaches only about
half of the planner's 30%: the planner looks ahead in the game and a network without
look-ahead cannot fully copy that from 400 games. PPO then did not improve it at all,
and on the unseen map it collapsed (score 13 against 77 for the DAgger agent). Our
guess is that a copy of a strong but noisy teacher made from few games over-fits to the
random maps it saw. AlphaZero runs the loop for many rounds with millions of games;
with our budget one round was not enough.

The best agent stays **the planner on top of the DAgger PPO agent (8c)**.

### Does it really learn?

`learning_check.py` tests the same agent before and after training, on the same games:

| agent (open map) | before training | after training |
|---|---|---|
| PPO | 0% wins, score −12 | 100% wins, score 118 |
| DQN | 0% wins, score −12 | 100% wins, score 118 |
| approximate Q-learning | score −32 | score 42 |

`tests/test_learning.py` checks this automatically on a small map.

### Conclusions

1. RL finds defenses that a simple hand written rule does not: on the open map greedy
   always loses, and both networks can play perfectly.
2. Learning on random maps gives a strategy that carries over to new maps. PPO did
   this best (51% wins against 14% for greedy).
3. The results depend a lot on the seed. With one seed we could have reported anything
   from "PPO loses" to "PPO is perfect", which is why every experiment has 3.
4. Hand made features (approximate Q-learning, the extra input layers) were less
   useful than letting a network learn from the raw board.
5. Learning and planning work best together: PPO alone wins 51% of new maps, PPO plus
   a short look-ahead with the game rules wins 79%.
6. When the enemies change every game (hard mode), learning from scratch did not beat
   the greedy rule, even when the agent could see all the waves to come. Starting from
   a copy of greedy and then using RL did on the open map (26% wins against 16%). On
   new random maps the RL agent alone only ties greedy (19% against 16% on 300 games);
   with the planner on top it clearly beats it (30% against 16%). On the unseen map no
   agent beat greedy in hard mode.
7. Not every good idea helped: a shorter copy loss and one round of expert iteration
   (copying the planner) did not beat that agent with our training budget.
8. Check what the agent is allowed to know. Our first planner secretly used the real
   future waves and looked 6 points better than it is; a unit test now guards this.

**Limits:** only 3 seeds, one board size, and DQN on random maps (and everything in
hard mode) might need much longer training than we could run on a CPU.

## What we would do next

1. **A better planner.** It now imagines one random future per move (ignoring the
   `--see-waves` preview) and tries only 3 moves, each played to the end of the game. Averaging over several imagined futures
   would pick moves that are good *on average*, not good for one lucky draw. Stopping
   each copy after the next wave and using the critic's value for the rest would make
   every check much cheaper, so it could try more moves. This needs no new training.
2. **Longer training in hard mode.** The reward is very noisy when the waves change,
   and 10,000 games on a CPU is a small budget for PPO.
3. **More seeds and longer tests** for the results that are close to the noise.
4. **More rounds of expert iteration**, with many more games per round than we could
   afford: one round made things worse (result 9b).

## Project structure

```
td/                  the game
  rules.py           costs, gold, lives, rewards
  enemies.py         enemy types, the 8 waves and the random waves (hard mode)
  maps.py            fixed maps and the random map generator
  paths.py           breadth first search distances and the shortest path
  legal.py           which placements are allowed
  coverage.py        tower range and coverage
  wave.py            plays a wave tick by tick
  observation.py     the board layers the networks see
  grid.py            the board: blocked cells, the path, action numbers, legal moves
  env.py             the environment: reset, step, waves, rewards
  render.py          the pygame window: pixel art board, then text on top
  pixel_art.py       pictures written as text (one letter per pixel), the pixel font
  art_buildings.py, art_enemies.py   the pixel pictures: towers, palisades, castle, goblin, footman, ogre
  panel.py           the side panel
  sprites.py, enemy_sprites.py   drawing the buildings and the enemies
  decor.py, units.py, board.py, particles.py   grass and road, moving units, arrows and effects
  overlay.py         "what the agent thinks" on the board
agents/
  baselines.py       random and greedy
  effects.py, features.py, approx_q.py    approximate Q-learning
  networks.py        the convolutional networks
  replay_buffer.py, dqn.py                DQN
  ppo.py, ppo_math.py   PPO and its formulas (GAE, clipped loss)
  planner.py         the planner: look-ahead in copies of the game
  imitation.py       copy a teacher before RL (behaviour cloning, DAgger, fading loss)
  scores.py          how much an agent likes each action (overlay, coach, planner)
  training.py        the play, train and evaluate loops
  loading.py         create, save and load agents
train.py, evaluate.py, play.py, human_play.py
experiment_list.py, run_experiments.py   every training run and how to run it
run_evaluations.py   every test of results/evaluations.json (the planner, the 300 game tests)
summarize.py, charts.py, heatmaps.py, make_gif.py, learning_check.py
tests/               unit tests for the game, the agents and the learning
models/experiments/  the trained model of every run
results/             charts, heat maps, gifs, and the results of every run
```

Every Python file is at most 120 lines. To learn the code, follow
[STUDY_PLAN.md](STUDY_PLAN.md): the files in the order to read them, with questions
to check yourself. [STUDY_GUIDE.md](STUDY_GUIDE.md) explains the theory behind
every part (MDPs, BFS, Q-learning, DQN, PPO, planning, imitation) and links each
idea to the lines of code that do it.

## Team

| member | part |
|---|---|
| 1 | the game, the baselines, human play, the visualizations |
| 2 | value based RL: approximate Q-learning and DQN |
| 3 | policy based RL: PPO, the experiments and the analysis |

`DESIGN.md` lists the files each member owns.

## Tests

```
python -m unittest -v
```

37 tests: paths, legal placements, waves, random waves, observations, the agents,
the action scores, the planner (it must not change the real game, and it must not know
the future random waves), copying a teacher, DAgger, and a test that approximate
Q-learning really improves with training.

## References

- Sutton and Barto, *Reinforcement Learning: An Introduction*, 2nd edition, 2018.
- Mnih et al., *Human-level control through deep reinforcement learning*, Nature 2015.
- van Hasselt, Guez and Silver, *Deep Reinforcement Learning with Double Q-learning*, AAAI 2016.
- Schulman et al., *Proximal Policy Optimization Algorithms*, 2017.
- Schulman et al., *High-Dimensional Continuous Control Using Generalized Advantage Estimation*, ICLR 2016.
- Huang and Ontañón, *A Closer Look at Invalid Action Masking in Policy Gradient Algorithms*, FLAIRS 2022.
- Tesauro and Galperin, *On-line Policy Improvement using Monte-Carlo Search*, NeurIPS 1996.
- Ross, Gordon and Bagnell, *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning* (DAgger), AISTATS 2011.
- Anthony, Tian and Barber, *Thinking Fast and Slow with Deep Learning and Tree Search* (expert iteration), NeurIPS 2017.
- Silver et al., *Mastering the game of Go with deep neural networks and tree search*, Nature 2016 (AlphaGo).
- Silver et al., *Mastering the game of Go without human knowledge*, Nature 2017 (AlphaGo Zero).
