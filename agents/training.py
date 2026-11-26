# Playing one training game with each kind of agent, and testing an agent.
# The three learners need different things after every step:
#   approxq: the features of the action it took
#   dqn:     the transition, for the replay buffer
#   ppo:     the probability of the action and the value, for the rollout

def run_episode(env, agent, kind):
    obs = env.reset()
    done = False
    while not done:
        if kind == "ppo":
            action, log_prob, value, mask = agent.sample(env, obs)
        else:
            action = agent.act(env, obs)
        if kind == "approxq":
            features = agent.features(env)[action]

        next_obs, reward, done, info = env.step(action)

        if kind == "approxq":
            agent.update(features, reward, env, done)
        elif kind == "dqn":
            agent.remember(obs, action, reward, next_obs, done, env.legal_mask())
        elif kind == "ppo":
            agent.remember(obs, mask, action, log_prob, value, reward, done)
            if agent.rollout_full():
                agent.learn(next_obs, env.legal_mask(), done)
        obs = next_obs
    agent.end_episode()
    return env.score, env.won, env.wave


def play_game(env, agent):
    # one game without random moves
    obs = env.reset()
    while not env.done:
        obs, reward, done, info = env.step(agent.act(env, obs, greedy=True))
    return env.score, env.won, env.wave, env.lives


def evaluate(env, agent, games=100):
    # the average result over test games, without random moves
    total = {"win_rate": 0.0, "score": 0.0, "waves": 0.0, "lives": 0.0}
    for game in range(games):
        score, won, waves, lives = play_game(env, agent)
        total["win_rate"] += won
        total["score"] += score
        total["waves"] += waves
        total["lives"] += lives
    for name in total:
        total[name] = total[name] / games
    return total
