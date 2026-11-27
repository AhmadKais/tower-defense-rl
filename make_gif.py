# Record one game of an agent as a gif (for the README and the slides).
#   python make_gif.py --agent ppo --model models/ppo_open.pt --map open
# The window is drawn off screen, so nothing opens.

import argparse
import os
import random

os.environ["SDL_VIDEODRIVER"] = "dummy"

import pygame
from PIL import Image

from agents.loading import load_agent
from td.env import TowerDefenseEnv
from td.legal import START
from td.render import GameView


def grab(view, frames):
    data = pygame.image.tobytes(view.screen, "RGB")
    frames.append(Image.frombytes("RGB", view.screen.get_size(), data))


class Recorder:
    # called by the wave every tick, keeps a picture of every Nth tick
    def __init__(self, view, every):
        self.view = view
        self.every = every
        self.ticks = 0
        self.frames = []

    def on_tick(self, enemies, shots):
        self.ticks += 1
        self.view.new_tick(enemies, shots)
        if self.ticks % self.every == 0:
            self.view.draw(enemies, shots)
            grab(self.view, self.frames)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", default="greedy")
    parser.add_argument("--model", default=None)
    parser.add_argument("--map", default="open")
    parser.add_argument("--random-waves", action="store_true", help="a new mix of enemies every game")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--every", type=int, default=3, help="keep every Nth tick of a wave")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    random.seed(args.seed)
    env = TowerDefenseEnv(args.map, seed=1000 + args.seed, random_waves=args.random_waves)
    agent = load_agent(args.agent, env, args.model)
    view = GameView(env, fps=1000)
    recorder = Recorder(view, args.every)
    frames = recorder.frames
    env.on_tick = recorder.on_tick
    obs = env.reset()
    view.message = args.agent
    view.draw()
    grab(view, frames)
    while not env.done:
        action = agent.act(env, obs, greedy=True)
        kind, cell = env.decode(action)
        obs, reward, done, info = env.step(action)
        if kind != START:
            view.draw()
            grab(view, frames)
    result = "won"
    if not env.won:
        result = "lost"
    view.message = f"{args.agent}: {result}"
    view.draw()
    for i in range(15):  # stay on the last frame for a moment
        grab(view, frames)

    out = args.out
    if out is None:
        out = f"results/{args.agent}_{args.map}.gif"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=80, loop=0)
    print(f"saved {out}: {len(frames)} frames, the agent {result}")


if __name__ == "__main__":
    main()
