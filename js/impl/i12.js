/* Implementation layer - Module 12 (reinforcement learning): basics */
(function () {
'use strict';

LML.addImpl('rl-basics', {
  deep: `<p><b>The formal model</b> is a Markov decision process: states, actions, a transition rule, a reward function and a discount. "Markov" means the current state holds everything needed to predict what happens next. If it does not (one camera frame has no velocity), add history to the state or use a model with memory.</p>
<p><b>Value functions.</b> <code>Q(s, a)</code> is the expected return after taking <code>a</code> in <code>s</code> and behaving well afterwards. The best values satisfy the Bellman equation <code>Q(s,a) = E[r + &gamma; max<sub>a'</sub> Q(s',a')]</code>. Q-learning applies it one sample at a time. The bracketed difference between target and estimate is the <b>temporal-difference error</b>. It learns the value of the greedy policy even while behaving exploratively ("off-policy").</p>
<p><b>Beyond tables.</b> A 5&times;5 grid has 100 state-action values. Images or user contexts have effectively infinitely many, so Q or the policy becomes a neural network. Deep Q-networks add a replay buffer and a slowly updated target network to keep training stable. Policy-gradient methods such as PPO adjust action probabilities directly and also handle continuous actions.</p>
<p><b>Cost.</b> RL needs many interactions: the toy grid already uses hundreds of episodes for 25 cells. That is why it is usually trained in simulators, or on logged decisions, and why a supervised or rule-based solution should be ruled out first.</p>
<p><b>Credit and reward design.</b> Sparse rewards (only at the goal) give little to learn from. Adding hints ("shaping") speeds learning but can change what is optimal: an agent paid for getting closer may circle to be paid again. Shaping of the form <code>&gamma;&Phi;(s') &minus; &Phi;(s)</code>, for a function &Phi; of the state, is known to leave the optimal policy unchanged.</p>
<p><b>Evaluation.</b> Results vary a lot between random seeds. Report several seeds, the spread and the worst case, with exploration switched off.</p>`,
  diagrams: [
    { type: 'seq', title: 'One training step', actors: ['Training loop', 'Environment', 'Q table'], msgs: [
      ['Training loop', 'Environment', 'reset(seed)'], ['Environment', 'Training loop', 'observation, info', 'dashed'],
      ['Training loop', 'Q table', 'values for this state'], ['Q table', 'Training loop', '4 estimates', 'dashed'],
      ['Training loop', 'Training loop', 'epsilon-greedy choice'], ['Training loop', 'Environment', 'step(action)'],
      ['Environment', 'Training loop', 'obs, reward, term, trunc', 'dashed'], ['Training loop', 'Q table', 'nudge Q towards target'],
      ['Training loop', 'Q table', 'Repeat until terminated or truncated', 'note']] },
    { type: 'flow', title: 'Learning from live decisions', caption: 'In a product you rarely let a learner update itself live. Log each decision <b>with the probability it was chosen</b>, join the outcome later, train offline, and release only through an evaluation gate. Safety rules in the policy service limit what exploration may ever do.', cols: [
      [{ id: 'app', label: 'Product', sub: 'users or devices', kind: 'user' }],
      [{ id: 'ev', label: 'Outcome events', sub: 'click, success, cost', kind: 'queue' }, { id: 'api', label: 'Policy service', sub: 'safe actions, explore', kind: 'service' }],
      [{ id: 'log', label: 'Decision log', sub: 'state, action, prob', kind: 'store' }],
      [{ id: 'train', label: 'Training job', sub: 'join reward, fit', kind: 'worker' }],
      [{ id: 'gate', label: 'Offline gate', sub: 'estimate, guardrails', kind: 'service' }, { id: 'reg', label: 'Policy registry', sub: 'versioned, rollback', kind: 'store' }]],
      edges: [['app', 'ev'], ['app', 'api', 'state'], ['ev', 'log', 'reward, id'], ['api', 'log', 'decision'], ['log', 'train'], ['train', 'gate'], ['gate', 'reg'], ['reg', 'api', 'deploy', 'dashed']],
      groups: [{ label: 'Offline', ids: ['train', 'gate', 'reg'] }] },
  ],
  steps: [
    'Write down state, actions, reward and when an episode ends. If a plain rule or a supervised model solves it, stop here.',
    'Build the environment (or a simulator) behind the standard <code>reset</code> / <code>step</code> interface and test it like any other code.',
    'Establish baselines first: a random policy and a simple hand-written one.',
    'Train the simplest method that fits (a table for small discrete problems), with a fixed exploration schedule and recorded seeds.',
    'Evaluate without exploration over many seeds, and watch episodes to see <i>how</i> the reward is being earned.',
    'Move to an established library implementation for neural methods rather than writing your own.',
    'Before real use, add hard limits on actions, full decision logging and a way to fall back to the baseline.',
  ],
  code: [
    { title: 'Q-learning from scratch', file: 'q_from_scratch.py', desc: 'Pure Python, the same grid as the playground. Over 20 seeds: never exploring stays near the treat, fading exploration finds the prize.', lang: 'python', src: String.raw`import random

GRID = [".P##.", "#..P.", "T..G.", ".....", "S...."]   # S start, T +1, G +10, P -5, # wall
REWARD = {"T": 1.0, "G": 10.0, "P": -5.0}               # these cells end the episode
MOVES = [(0, -1), (1, 0), (0, 1), (-1, 0)]
START = (0, 4)

def step(state, action):
    x, y = state[0] + MOVES[action][0], state[1] + MOVES[action][1]
    if not (0 <= x < 5 and 0 <= y < 5) or GRID[y][x] == "#":
        x, y = state                                    # bumped: stay put
    cell = GRID[y][x]
    return (x, y), REWARD.get(cell, 0.0), cell in REWARD

def choose(values, eps, rng):
    if rng.random() < eps:
        return rng.randrange(4)                         # explore
    best = max(values)
    return rng.choice([a for a, v in enumerate(values) if v == best])   # exploit

def train(eps, fade, seed, episodes=400, alpha=0.5, gamma=0.9):
    rng = random.Random(seed)
    q = {(x, y): [0.0] * 4 for x in range(5) for y in range(5)}
    returns = []
    for ep in range(episodes):
        e = max(0.02, eps * (1 - ep / 300)) if fade else eps
        state, total = START, 0.0
        for _ in range(60):
            action = choose(q[state], e, rng)
            nxt, reward, done = step(state, action)
            target = reward + (0.0 if done else gamma * max(q[nxt]))
            q[state][action] += alpha * (target - q[state][action])
            state, total = nxt, total + reward
            if done:
                break
        returns.append(total)
    return q, sum(returns[-50:]) / 50

if __name__ == "__main__":
    for name, eps, fade in [("never", 0.0, False), ("50%", 0.5, False), ("fade", 1.0, True)]:
        results = [train(eps, fade, seed)[1] for seed in range(20)]
        print(f"{name:6s} mean return over last 50 episodes: {sum(results) / 20:.2f}")

# Output:
# never  mean return over last 50 episodes: 1.45
# 50%    mean return over last 50 episodes: 8.12
# fade   mean return over last 50 episodes: 10.00`,
      explain: [['3-6', 'The whole world: map, rewards, moves, start.'], ['8-13', 'The environment rule: next state, reward, whether the episode ended.'], ['15-19', 'Epsilon-greedy with random tie-breaking; without it the agent would always try the first action.'], ['25-26', 'Exploration fades linearly to a small floor over 300 episodes.'], ['31-32', 'The Q-learning update.']] },
    { title: 'The same world as a Gymnasium environment', file: 'grid_env.py', desc: '<a href="https://gymnasium.farama.org/" target="_blank" rel="noopener">Gymnasium</a> is the common Python interface for RL environments. Tested with gymnasium 1.4.0.', lang: 'python', src: String.raw`import gymnasium as gym
from gymnasium import spaces

from q_from_scratch import GRID, START, step

class GridPrize(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, render_mode=None):
        self.render_mode = render_mode
        self.observation_space = spaces.Discrete(25)    # which cell the agent is on
        self.action_space = spaces.Discrete(4)          # up, right, down, left
        self.pos = START

    def _obs(self):
        return self.pos[1] * 5 + self.pos[0]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)                        # seeds self.np_random
        self.pos = START
        return self._obs(), {}

    def step(self, action):
        self.pos, reward, terminated = step(self.pos, int(action))
        return self._obs(), reward, terminated, False, {}   # time limit is added by a wrapper

    def render(self):
        rows = [list(r) for r in GRID]
        rows[self.pos[1]][self.pos[0]] = "A"
        return "\n".join("".join(r) for r in rows)

gym.register(id="lml/GridPrize-v0", entry_point=GridPrize, max_episode_steps=60)`,
      explain: [['11-12', 'Declare what observations and actions look like, so generic tools can use the environment.'], ['18-21', '<code>reset</code> takes a seed and returns <code>(observation, info)</code>.'], ['23-25', '<code>step</code> returns five values. <code>terminated</code> is a real ending; <code>truncated</code> is a cut-off.'], ['32', 'Registering with <code>max_episode_steps</code> makes <code>gym.make</code> add the time limit.']] },
    { title: 'Train and evaluate', file: 'train_gym.py', desc: 'Checks the environment, trains 10 seeds and evaluates each greedy policy without exploration. Needs <code>numpy</code> and <code>gymnasium</code>.', lang: 'python', src: String.raw`import numpy as np
import gymnasium as gym
from gymnasium.utils.env_checker import check_env

import grid_env  # noqa: F401  (registers lml/GridPrize-v0)

def train(env, episodes=400, alpha=0.5, gamma=0.9, seed=0):
    rng = np.random.default_rng(seed)
    env.action_space.seed(seed)
    q = np.zeros((env.observation_space.n, env.action_space.n))
    obs, _ = env.reset(seed=seed)
    for ep in range(episodes):
        eps = max(0.02, 1.0 - ep / 300)
        done = False
        while not done:
            if rng.random() < eps:
                action = env.action_space.sample()
            else:
                action = rng.choice(np.flatnonzero(q[obs] == q[obs].max()))
            nxt, reward, terminated, truncated, _ = env.step(action)
            # a time limit is not a real ending: only 'terminated' drops the future value
            target = reward + (0.0 if terminated else gamma * q[nxt].max())
            q[obs, action] += alpha * (target - q[obs, action])
            obs, done = nxt, terminated or truncated
        obs, _ = env.reset()
    return q

def evaluate(env, q, episodes=100, seed=10_000):
    returns = []
    for i in range(episodes):
        obs, _ = env.reset(seed=seed + i)
        total, done = 0.0, False
        while not done:                                 # no exploration, no learning
            obs, reward, terminated, truncated, _ = env.step(int(q[obs].argmax()))
            total, done = total + reward, terminated or truncated
        returns.append(total)
    return float(np.mean(returns))

if __name__ == "__main__":
    env = gym.make("lml/GridPrize-v0")
    check_env(env.unwrapped, skip_render_check=True)
    scores = [evaluate(env, train(env, seed=s)) for s in range(10)]
    print("greedy return per seed:", scores)
    print("mean", np.mean(scores), "worst", min(scores))

# Output:
# greedy return per seed: [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]
# mean 10.0 worst 10.0`,
      explain: [['8-11', 'Seed every source of randomness: your generator, the action space and the environment.'], ['16-19', 'Explore or exploit.'], ['20-24', 'Bootstrap from the next state unless the episode truly terminated.'], ['28-37', 'Evaluation is separate: greedy actions, no updates.'], ['41', '<code>check_env</code> catches common interface mistakes.']] },
  ],
  pitfalls: [
    ['The reward is not what you meant', 'Agents find shortcuts: collecting a bonus in a loop, or ending episodes early to avoid penalties. Watch behaviour, not only the score, and keep a separate success metric the agent is not trained on.'],
    ['Treating a time limit as the end', 'If a truncated episode is learned as terminal, states near the limit look worthless. Use <code>terminated</code> to decide whether to bootstrap, and either flag to reset.'],
    ['Judging from one run', 'One lucky seed proves little. Train several, report the median and the worst, and compare against a random and a hand-written baseline.'],
    ['Exploring on real users', 'A random action can be expensive or unsafe. Restrict the action set, cap the exploration rate, and never explore where one bad action is unacceptable.'],
    ['A world that moves', 'Users and markets change, and the policy itself changes the data it later learns from. Keep a small stable control group and monitor for <a href="#/lesson/drift">drift</a>.'],
  ],
  prod: [
    'State, action, reward and termination are written down and covered by environment tests.',
    'Every decision is logged with state, action, policy version and the probability of that action.',
    'Hard safety constraints are enforced outside the learned policy.',
    'Release gate compares the candidate with the current policy over many seeds or on logged data, then a limited rollout.',
    'Automatic fallback to a baseline policy, with alerts on reward and guardrail metrics.',
    'Training runs record seeds, library versions and configuration.',
  ],
  debug: {
    title: 'Find the bug: the time limit',
    desc: 'This environment cuts episodes off after a fixed number of steps. The code runs, but the values it learns near the cut-off come out wrong. Click the wrong line.',
    lang: 'python',
    src: ['def run_episode(env, q, rng, eps, alpha=0.5, gamma=0.9):',
      '    state, _ = env.reset()',
      '    done = False',
      '    while not done:',
      '        if rng.random() < eps:',
      '            action = rng.randrange(len(q[state]))',
      '        else:',
      '            action = max(range(len(q[state])), key=q[state].__getitem__)',
      '        nxt, reward, terminated, truncated, _ = env.step(action)',
      '        done = terminated or truncated',
      '        target = reward + (0.0 if done else gamma * max(q[nxt]))',
      '        q[state][action] += alpha * (target - q[state][action])',
      '        state = nxt',
      '    return q'].join('\n'),
    bad: 11,
    why: 'Only a real ending removes the future value: <code>target = reward + (0.0 if terminated else gamma * max(q[nxt]))</code>. After a time-limit cut-off the state still has a future; the loop just stops watching it.',
    hint: 'The two flags mean different things. Which of them says that nothing could have happened afterwards?',
  },
});
})();
