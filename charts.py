# Learning curve charts for summarize.py: the win rate during training, averaged over
# the seeds (line = mean, band = +- 1 standard deviation).

import csv
import statistics

import matplotlib.pyplot as plt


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
