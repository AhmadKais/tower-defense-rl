# Creating agents by name, and loading trained ones.

from agents.baselines import GreedyAgent, RandomAgent

AGENT_NAMES = ["random", "greedy"]


def load_agent(kind, env, path=None):
    if kind == "random":
        return RandomAgent()
    if kind == "greedy":
        return GreedyAgent()
    raise ValueError("unknown agent: " + kind)
