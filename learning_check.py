# Does the agent really learn from the reward? Compares, on the same test games:
#   - the same agent before training (random starting weights)
#   - the trained agent
# and shows the win rate at the start and at the end of its training log.
#   python learning_check.py --agent ppo --model models/ppo_open.pt --map open

import argparse
import csv
import os
import random

import torch

from agents.loading import load_agent, new_agent
from agents.training import evaluate
from td.env import TowerDefenseEnv


def training_log(model_path):
    # models/x.pt -> results/x.csv
    name = os.path.splitext(model_path)[0]
    name = name[len("models/"):]
    path = "results/" + name + ".csv"
    if not os.path.exists(path):
        return None
    rows = []
    with open(path) as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def share(rows, key):
    total = 0.0
    for row in rows:
        total += float(row[key])
    return total / len(rows)


def show(label, result):
    print(f"{label:22s} wins {result['win_rate']:4.0%}  score {result['score']:6.1f}  "
          f"waves {result['waves']:3.1f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--map", default="open")
    parser.add_argument("--games", type=int, default=50)
    args = parser.parse_args()

    random.seed(0)
    torch.manual_seed(0)
    env = TowerDefenseEnv(args.map, seed=1000)
    before = new_agent(args.agent, env, 1)
    show("before training", evaluate(env, before, args.games))
    trained = load_agent(args.agent, env, args.model)
    show("after training", evaluate(env, trained, args.games))

    rows = training_log(args.model)
    if rows is not None and len(rows) >= 200:
        print(f"training log: first 100 games {share(rows[:100], 'won'):.0%} wins, "
              f"score {share(rows[:100], 'score'):.1f} | last 100 games "
              f"{share(rows[-100:], 'won'):.0%} wins, score {share(rows[-100:], 'score'):.1f}")


if __name__ == "__main__":
    main()
