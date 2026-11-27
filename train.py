# Train one agent.
#   python train.py --agent approxq --map open --episodes 1000
#   python train.py --agent dqn --map random --episodes 4000 --seed 1
#   python train.py --agent ppo --map open --name experiments/ppo_open_seed0
# Saves the model in models/, the training log and the test result in results/.

import argparse
import csv
import json
import os
import random

import numpy as np
import torch

from agents.loading import LEARNERS, model_extension, new_agent
from agents.training import evaluate, run_episode
from td.env import TowerDefenseEnv
from td.observation import CHANNEL_NAMES


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", choices=LEARNERS, default="approxq")
    parser.add_argument("--map", default="open", help="open, rocks, unseen, random or a file")
    parser.add_argument("--test-map", default=None, help="map for the final test (default: --map)")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--name", default=None, help="run name, used for the output files")
    parser.add_argument("--test-games", type=int, default=100)
    parser.add_argument("--extra-tests", nargs="*", default=[],
                        help="more maps to test on at the end (generalization)")
    parser.add_argument("--no-double", action="store_true", help="DQN without double DQN")
    parser.add_argument("--small-dqn", action="store_true", help="DQN with a smaller network")
    parser.add_argument("--hide", nargs="*", default=[], choices=CHANNEL_NAMES,
                        help="observation grids to leave out (ablation)")
    parser.add_argument("--random-waves", action="store_true", help="a new mix of enemies every game")
    parser.add_argument("--threads", type=int, default=None, help="cpu threads for torch")
    return parser.parse_args()


def print_progress(log, agent, kind):
    last = log[-50:]
    score = 0.0
    wins = 0
    waves = 0
    for episode, s, won, w in last:
        score += s
        wins += won
        waves += w
    n = len(last)
    line = f"episode {len(log):5d} | score {score / n:6.1f} | wins {wins / n:4.0%}"
    line += f" | waves {waves / n:3.1f}"
    if kind == "approxq" or kind == "dqn":
        line += f" | epsilon {agent.epsilon():.2f}"
    print(line, flush=True)


def main():
    args = parse_args()
    name = args.name
    if name is None:
        name = args.agent + "_" + args.map
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    if args.threads is not None:
        torch.set_num_threads(args.threads)

    hidden = []
    for channel in args.hide:
        hidden.append(CHANNEL_NAMES.index(channel))
    env = TowerDefenseEnv(args.map, seed=args.seed, hidden_channels=hidden,
                          random_waves=args.random_waves)
    agent = new_agent(args.agent, env, args.episodes, double_dqn=not args.no_double,
                      small_dqn=args.small_dqn)

    log = []
    for episode in range(1, args.episodes + 1):
        score, won, waves = run_episode(env, agent, args.agent)
        log.append((episode, score, int(won), waves))
        if episode % 50 == 0:
            print_progress(log, agent, args.agent)

    model_file = "models/" + name + model_extension(args.agent)
    os.makedirs(os.path.dirname(model_file), exist_ok=True)
    agent.save(model_file)
    print("saved model to", model_file)
    os.makedirs(os.path.dirname("results/" + name), exist_ok=True)
    with open("results/" + name + ".csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "score", "won", "waves"])
        for row in log:
            writer.writerow(row)

    # random maps are tested on other random maps than the ones it trained on
    test_map = args.test_map
    if test_map is None:
        test_map = args.map
    test_env = TowerDefenseEnv(test_map, seed=1000, hidden_channels=hidden,
                               random_waves=args.random_waves)
    result = evaluate(test_env, agent, args.test_games)
    print(f"test on {test_map}: wins {result['win_rate']:.0%}, score {result['score']:.1f}, "
          f"waves {result['waves']:.1f}, lives {result['lives']:.1f}")
    result["seed"] = args.seed
    result["episodes"] = args.episodes
    result["test_map"] = test_map
    for map_name in args.extra_tests:
        extra_env = TowerDefenseEnv(map_name, seed=1000, hidden_channels=hidden,
                                    random_waves=args.random_waves)
        extra = evaluate(extra_env, agent, args.test_games)
        print(f"test on {map_name}: wins {extra['win_rate']:.0%}, score {extra['score']:.1f}")
        result["on " + map_name] = extra
    with open("results/" + name + "_test.json", "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
