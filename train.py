# Train one agent.
#   python train.py --agent approxq --map open --episodes 1000
#   python train.py --agent ppo --map open --name experiments/ppo_open_seed0
# Saves the model in models/, the training log and the test result in results/.

import argparse
import csv
import json
import os
import random

import numpy as np
import torch

from agents.imitation import start_from_teacher
from agents.loading import LEARNERS, load_teacher, model_extension, new_agent
from agents.training import evaluate, print_progress, run_episode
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
    parser.add_argument("--see-waves", action="store_true",
                        help="random waves, and the agent sees all the waves to come")
    parser.add_argument("--imitate", type=int, default=0, help="PPO first copies a teacher")
    parser.add_argument("--dagger", type=int, default=0, help="DAgger rounds (with --imitate)")
    parser.add_argument("--fade", type=float, default=0.5, help="part of RL with a copy loss")
    parser.add_argument("--teacher", default=None, help="PPO model: copy the planner on it")
    parser.add_argument("--threads", type=int, default=None, help="cpu threads for torch")
    return parser.parse_args()


def make_env(map_name, seed, args):
    hidden = []
    for channel in args.hide:
        hidden.append(CHANNEL_NAMES.index(channel))
    return TowerDefenseEnv(map_name, seed=seed, hidden_channels=hidden,
                           random_waves=args.random_waves, see_waves=args.see_waves)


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

    if args.see_waves:
        args.random_waves = True
    env = make_env(args.map, args.seed, args)
    agent = new_agent(args.agent, env, args.episodes, double_dqn=not args.no_double,
                      small_dqn=args.small_dqn)
    test_map = args.test_map  # random maps are tested on other maps than in training
    if test_map is None:
        test_map = args.map
    copied = None
    if args.imitate > 0:
        teacher = load_teacher(env, args.teacher)
        start_from_teacher(agent, env, teacher, args.imitate, args.dagger,
                           int(args.episodes * args.fade))
        copied = evaluate(make_env(test_map, 1000, args), agent, args.test_games)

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

    test_env = make_env(test_map, 1000, args)
    result = evaluate(test_env, agent, args.test_games)
    print(f"test on {test_map}: wins {result['win_rate']:.0%}, score {result['score']:.1f}, "
          f"waves {result['waves']:.1f}, lives {result['lives']:.1f}")
    result["seed"] = args.seed
    result["episodes"] = args.episodes
    result["test_map"] = test_map
    if copied is not None:
        result["after copying"] = copied
    for map_name in args.extra_tests:
        extra_env = make_env(map_name, 1000, args)
        extra = evaluate(extra_env, agent, args.test_games)
        print(f"test on {map_name}: wins {extra['win_rate']:.0%}, score {extra['score']:.1f}")
        result["on " + map_name] = extra
    with open("results/" + name + "_test.json", "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
