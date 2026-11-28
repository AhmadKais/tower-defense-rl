# Runs every experiment with 3 seeds, a few trainings at the same time.
# Runs that already finished are skipped, so it can be stopped and started again.
#   python run_experiments.py
#   python run_experiments.py --only ppo_open dqn_open --workers 4
# Afterwards: python summarize.py

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

SEEDS = [0, 1, 2]

# the slowest ones come first so the workers stay busy until the end
EXPERIMENTS = {
    # 2. a new random map every game, tested on other random maps and on "unseen"
    "dqn_random": ["--agent", "dqn", "--map", "random", "--episodes", "10000",
                   "--extra-tests", "unseen", "open"],
    "ppo_random": ["--agent", "ppo", "--map", "random", "--episodes", "10000",
                   "--extra-tests", "unseen", "open"],
    # 1. one fixed map where the greedy strategy loses
    "dqn_open": ["--agent", "dqn", "--map", "open", "--episodes", "3000"],
    "ppo_open": ["--agent", "ppo", "--map", "open", "--episodes", "3000"],
    "approxq_open": ["--agent", "approxq", "--map", "open", "--episodes", "1000"],
    # 3. trained on the unseen map itself, to compare with the random map agents
    "dqn_unseen": ["--agent", "dqn", "--map", "unseen", "--episodes", "3000"],
    "ppo_unseen": ["--agent", "ppo", "--map", "unseen", "--episodes", "3000"],
    "approxq_random": ["--agent", "approxq", "--map", "random", "--episodes", "1000",
                       "--extra-tests", "unseen", "open"],
    # 5. hard mode: a new random mix of enemies every game, so nothing can be memorized
    "ppo_random_waves": ["--agent", "ppo", "--map", "random", "--episodes", "10000",
                         "--random-waves", "--extra-tests", "open", "unseen"],
    "dqn_open_waves": ["--agent", "dqn", "--map", "open", "--episodes", "3000",
                       "--random-waves"],
    "ppo_open_waves": ["--agent", "ppo", "--map", "open", "--episodes", "3000",
                       "--random-waves"],
    # 6. hard mode again, but the agent also sees all the waves still to come
    "ppo_random_seen": ["--agent", "ppo", "--map", "random", "--episodes", "10000",
                        "--see-waves", "--extra-tests", "open", "unseen"],
    "dqn_open_seen": ["--agent", "dqn", "--map", "open", "--episodes", "3000", "--see-waves"],
    "ppo_open_seen": ["--agent", "ppo", "--map", "open", "--episodes", "3000", "--see-waves"],
    # 7. the same, but PPO first copies the greedy agent (1000 games), then RL goes on
    "ppo_random_teacher": ["--agent", "ppo", "--map", "random", "--episodes", "10000",
                           "--see-waves", "--imitate", "1000", "--extra-tests", "open", "unseen"],
    "ppo_open_teacher": ["--agent", "ppo", "--map", "open", "--episodes", "3000",
                         "--see-waves", "--imitate", "1000"],
    # 8. better copying: 3 DAgger rounds, the critic learns too, a fading copy loss
    "ppo_random_dagger": ["--agent", "ppo", "--map", "random", "--episodes", "10000",
                          "--see-waves", "--imitate", "1000", "--dagger", "3",
                          "--extra-tests", "open", "unseen"],
    "ppo_open_dagger": ["--agent", "ppo", "--map", "open", "--episodes", "3000",
                        "--see-waves", "--imitate", "1000", "--dagger", "3"],
    # 4. ablations on the open map
    "dqn_open_small": ["--agent", "dqn", "--map", "open", "--episodes", "3000",
                       "--small-dqn"],
    "dqn_open_no_double": ["--agent", "dqn", "--map", "open", "--episodes", "3000",
                           "--no-double"],
    "ppo_open_no_path": ["--agent", "ppo", "--map", "open", "--episodes", "3000",
                         "--hide", "path", "distance"],
    "ppo_open_no_coverage": ["--agent", "ppo", "--map", "open", "--episodes", "3000",
                             "--hide", "coverage"],
}


def run_job(experiment, seed):
    name = f"experiments/{experiment}_seed{seed}"
    if os.path.exists("results/" + name + "_test.json"):
        print(f"skip  {name} (already done)", flush=True)
        return
    command = [sys.executable, "train.py"] + EXPERIMENTS[experiment]
    command += ["--seed", str(seed), "--name", name, "--threads", "1"]
    print(f"start {name}", flush=True)
    start = time.time()
    with open("results/" + name + ".log", "w") as log_file:
        result = subprocess.run(command, stdout=log_file, stderr=subprocess.STDOUT)
    minutes = (time.time() - start) / 60
    if result.returncode == 0:
        print(f"done  {name} in {minutes:.1f} min", flush=True)
    else:
        print(f"FAILED {name}, see results/{name}.log", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=None, help="experiment names to run")
    # 3 at a time: 6 used too much memory together with other programs
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    names = list(EXPERIMENTS)
    if args.only is not None:
        names = args.only
    os.makedirs("results/experiments", exist_ok=True)

    jobs = []
    for experiment in names:
        for seed in SEEDS:
            jobs.append((experiment, seed))
    print(f"{len(jobs)} runs, {args.workers} at a time")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for experiment, seed in jobs:
            pool.submit(run_job, experiment, seed)
    print("all done, now run: python summarize.py")


if __name__ == "__main__":
    main()
