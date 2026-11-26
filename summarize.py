# Summarizes the runs from run_experiments.py: a table with the mean and the spread
# over the seeds, and learning curve charts (line = mean, band = +- 1 std).
#   python summarize.py

import csv
import glob
import json
import os
import statistics

import matplotlib.pyplot as plt

FOLDER = "results/experiments"

CHARTS = {
    "open_map.png": ["approxq_open", "dqn_open", "ppo_open"],
    "random_maps.png": ["approxq_random", "dqn_random", "ppo_random"],
    "ablations.png": ["ppo_open", "ppo_open_no_path", "ppo_open_no_coverage", "dqn_open_small",
                      "dqn_open", "dqn_open_no_double"],
}
EXTRA_MAPS = ["unseen", "open"]


def find_runs():
    # experiment name -> list of run paths without the extension
    runs = {}
    for path in sorted(glob.glob(FOLDER + "/*_test.json")):
        base = os.path.basename(path)
        name = base[:base.rindex("_seed")]
        if name not in runs:
            runs[name] = []
        runs[name].append(path[:-len("_test.json")])
    return runs


def moving_average(values, window=50):
    result = []
    total = 0.0
    for i in range(len(values)):
        total += values[i]
        if i >= window:
            total -= values[i - window]
        result.append(total / min(i + 1, window))
    return result


def win_curve(run):
    wins = []
    with open(run + ".csv") as f:
        for row in csv.DictReader(f):
            wins.append(float(row["won"]) * 100)
    return moving_average(wins)


def mean_std(values):
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def cell(values, percent):
    if len(values) == 0:
        return ""
    mean, std = mean_std(values)
    if percent:
        return f"{mean * 100:.0f}% ± {std * 100:.0f}"
    return f"{mean:.0f} ± {std:.0f}"


def print_table(runs):
    header = "| experiment | seeds | test wins | test score | waves |"
    for map_name in EXTRA_MAPS:
        header += f" wins on {map_name} |"
    print(header)
    print("|---" * (5 + len(EXTRA_MAPS)) + "|")
    for name in runs:
        values = {"win_rate": [], "score": [], "waves": []}
        extra = {}
        for map_name in EXTRA_MAPS:
            extra[map_name] = []
        for run in runs[name]:
            with open(run + "_test.json") as f:
                result = json.load(f)
            for key in values:
                values[key].append(result[key])
            for map_name in EXTRA_MAPS:
                if "on " + map_name in result:
                    extra[map_name].append(result["on " + map_name]["win_rate"])
        line = (f"| {name} | {len(runs[name])} | {cell(values['win_rate'], True)} "
                f"| {cell(values['score'], False)} | {cell(values['waves'], False)} |")
        for map_name in EXTRA_MAPS:
            line += f" {cell(extra[map_name], True)} |"
        print(line)


def plot_chart(filename, names, runs):
    plt.figure(figsize=(7, 4.5))
    for name in names:
        if name not in runs:
            continue
        curves = []
        for run in runs[name]:
            curves.append(win_curve(run))
        length = len(curves[0])
        for curve in curves:
            length = min(length, len(curve))
        means = []
        lows = []
        highs = []
        for i in range(length):
            points = []
            for curve in curves:
                points.append(curve[i])
            mean, std = mean_std(points)
            means.append(mean)
            lows.append(mean - std)
            highs.append(mean + std)
        episodes = range(1, length + 1)
        plt.plot(episodes, means, label=f"{name} ({len(curves)} seeds)")
        plt.fill_between(episodes, lows, highs, alpha=0.2)
    plt.title("win rate % in training (moving avg of 50), mean ± std over seeds")
    plt.xlabel("episode")
    plt.ylim(-5, 105)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/" + filename, dpi=120)
    plt.close()
    print("saved results/" + filename)


def main():
    runs = find_runs()
    if len(runs) == 0:
        print("no finished runs yet, start them with: python run_experiments.py")
        return
    print_table(runs)
    print()
    for filename in CHARTS:
        plot_chart(filename, CHARTS[filename], runs)


if __name__ == "__main__":
    main()
