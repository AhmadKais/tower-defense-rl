# Runs every test in results/evaluations.json again: the baselines, the planner on
# the trained models, and the longer 300 game tests of hard mode. Needs the trained
# models of run_experiments.py. The planner runs are slow (hours on a CPU).
#   python run_evaluations.py
#   python run_evaluations.py --only "greedy 300" --workers 4
# (The "planner sees future" entries came from the first planner, which had a bug:
# it used the real future waves. They are kept in the results only to compare.)

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from experiment_list import SEEDS

M = "models/experiments/"
ALL_MAPS = ["open", "rocks", "unseen", "random"]
HARD_MAPS = ["random", "open", "unseen"]


def evaluation_list():
    # label -> the options for evaluate.py
    tests = {}
    tests["random"] = ["--agent", "random", "--maps"] + ALL_MAPS
    tests["greedy"] = ["--agent", "greedy", "--maps"] + ALL_MAPS
    tests["random (random waves)"] = ["--agent", "random", "--random-waves", "--maps"] + ALL_MAPS
    tests["greedy (random waves)"] = ["--agent", "greedy", "--random-waves", "--maps"] + ALL_MAPS
    tests["greedy 300"] = ["--agent", "greedy", "--random-waves", "--games", "300",
                           "--maps"] + HARD_MAPS
    for seed in SEEDS:
        s = str(seed)
        # result 5: the planner on PPO from random maps, fixed waves
        tests["planner_ppo_random_seed" + s] = [
            "--agent", "planner", "--model", M + "ppo_random_seed" + s + ".pt",
            "--maps", "open", "unseen", "random"]
        # result 6: the planner on PPO trained in hard mode from scratch
        tests["planner hard seed" + s] = [
            "--agent", "planner", "--model", M + "ppo_random_waves_seed" + s + ".pt",
            "--random-waves", "--maps", "random", "open"]
        # result 8a: the planner on the agent that copied greedy
        tests["planner teacher seed" + s] = [
            "--agent", "planner", "--model", M + "ppo_random_teacher_seed" + s + ".pt",
            "--see-waves", "--maps"] + HARD_MAPS
        # result 8c: the DAgger agent alone and with the planner, 300 games
        tests["ppo dagger seed" + s + " 300"] = [
            "--agent", "ppo", "--model", M + "ppo_random_dagger_seed" + s + ".pt",
            "--see-waves", "--games", "300", "--maps"] + HARD_MAPS
        tests["planner dagger seed" + s + " 300"] = [
            "--agent", "planner", "--model", M + "ppo_random_dagger_seed" + s + ".pt",
            "--see-waves", "--games", "300", "--maps"] + HARD_MAPS
        # result 9b: the planner on the agent from expert iteration
        tests["planner expert seed" + s] = [
            "--agent", "planner", "--model", M + "ppo_random_expert_seed" + s + ".pt",
            "--see-waves", "--maps"] + HARD_MAPS
    return tests


def run_test(label, options):
    name = label
    if name.endswith(" (random waves)"):  # evaluate.py adds this itself
        name = name[:-len(" (random waves)")]
    command = [sys.executable, "evaluate.py", "--label", name] + options
    print("start", label, flush=True)
    result = subprocess.run(command)
    if result.returncode != 0:
        print("FAILED", label, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=None, help="labels to run")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    tests = evaluation_list()
    labels = list(tests)
    if args.only is not None:
        labels = args.only
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for label in labels:
            pool.submit(run_test, label, tests[label])
    print("all done, the results are in results/evaluations.json")


if __name__ == "__main__":
    main()
