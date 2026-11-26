# Where does an agent build? Plays some games and counts, for every cell, how often
# it ends the game with a wall or a tower there. Rocks are gray, spawn and base marked.
#   python heatmaps.py --agent greedy --map open
#   python heatmaps.py --agent dqn --model models/dqn_open.pt --map open

import argparse
import os
import random

import matplotlib.pyplot as plt
import numpy as np

from agents.loading import load_agent
from agents.training import play_game
from td.env import TowerDefenseEnv


def count_buildings(env, agent, games):
    walls = np.zeros((env.height, env.width))
    towers = np.zeros((env.height, env.width))
    for game in range(games):
        play_game(env, agent)
        walls += env.walls
        towers += env.tower_grid
    return walls / games, towers / games


def draw(ax, env, counts, title, color_map):
    image = ax.imshow(counts, cmap=color_map, vmin=0, vmax=1)
    rocks = np.ma.masked_where(~env.rocks, env.rocks)
    ax.imshow(rocks, cmap="gray", vmin=0, vmax=2)
    ax.text(env.spawn[1], env.spawn[0], "S", ha="center", va="center", fontsize=14,
            color="green", weight="bold")
    ax.text(env.base[1], env.base[0], "B", ha="center", va="center", fontsize=14,
            color="red", weight="bold")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    return image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", default="greedy")
    parser.add_argument("--model", default=None)
    parser.add_argument("--map", default="open")
    parser.add_argument("--games", type=int, default=50)
    parser.add_argument("--label", default=None)
    args = parser.parse_args()

    random.seed(0)
    env = TowerDefenseEnv(args.map, seed=1000)
    agent = load_agent(args.agent, env, args.model)
    walls, towers = count_buildings(env, agent, args.games)
    label = args.label
    if label is None:
        label = args.agent

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    draw(axes[0], env, walls, label + ": walls", "Oranges")
    image = draw(axes[1], env, towers, label + ": towers", "Blues")
    fig.colorbar(image, ax=list(axes), shrink=0.8, label="share of games")
    os.makedirs("results", exist_ok=True)
    path = f"results/heatmap_{label}_{args.map}.png"
    plt.savefig(path, dpi=110, bbox_inches="tight")
    print("saved", path)


if __name__ == "__main__":
    main()
