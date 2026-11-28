# The experiments for run_experiments.py: name -> the options for train.py.
# Every experiment runs once per seed; "{seed}" in an option is replaced by the seed.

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
    # 9. the same, but the copy loss only in the first 10% of PPO training
    "ppo_random_dagger_fast": ["--agent", "ppo", "--map", "random", "--episodes", "10000",
                               "--see-waves", "--imitate", "1000", "--dagger", "3",
                               "--fade", "0.1", "--extra-tests", "open", "unseen"],
    "ppo_open_dagger_fast": ["--agent", "ppo", "--map", "open", "--episodes", "3000",
                             "--see-waves", "--imitate", "1000", "--dagger", "3",
                             "--fade", "0.1"],
    # 10. expert iteration: copy the planner on top of the agent from 8 (same seed)
    "ppo_random_expert": ["--agent", "ppo", "--map", "random", "--episodes", "10000",
                          "--see-waves", "--imitate", "400", "--dagger", "2",
                          "--teacher", "models/experiments/ppo_random_dagger_seed{seed}.pt",
                          "--extra-tests", "open", "unseen"],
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
