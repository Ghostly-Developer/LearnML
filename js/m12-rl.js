/* Module 12 - Reinforcement learning: the basics. */
(function () {
'use strict';
const { h, ui, M, Task } = LML;

/* ===================================================================== */
/* PURE LOGIC (no DOM): a tiny grid world and an agent that really learns */
/* ===================================================================== */
/*PURE-START*/
const MAP = ['.P##.', '#..P.', 'T..G.', '.....', 'S....']; // S start, T +1, G +10, P -5, # wall
const REWARD = { G: 10, T: 1, P: -5 };                     // stepping on one of these ends the episode
const MOVES = [[0, -1], [1, 0], [0, 1], [-1, 0]];          // up, right, down, left
const MAX_STEPS = 60, EPISODES = 400, DECAY_OVER = 300;
function parseGrid(map) { const cells = map.join('').split(''); return { W: map[0].length, H: map.length, cells, start: cells.indexOf('S') }; }
/* the environment: takes a state and an action, answers with next state, reward, finished */
function envStep(g, s, a) {
  const x = s % g.W + MOVES[a][0], y = Math.floor(s / g.W) + MOVES[a][1];
  let n = s;
  if (x >= 0 && x < g.W && y >= 0 && y < g.H && g.cells[y * g.W + x] !== '#') n = y * g.W + x; // else bump: stay
  const k = g.cells[n];
  return { s: n, r: REWARD[k] || 0, done: k in REWARD };
}
/* q[state][action] = the agent's current estimate of the discounted reward that follows */
const newAgent = (g, seed) => ({ q: g.cells.map(() => [0, 0, 0, 0]), rand: M.rng(seed), ep: 0, returns: [] });
function greedyAction(qs, rand) { const m = Math.max(...qs); const best = [0, 1, 2, 3].filter(a => qs[a] === m); return best[Math.floor(rand() * best.length)]; }
const epsilonAt = (o, ep) => (o.decay ? Math.max(.02, o.eps * (1 - ep / DECAY_OVER)) : o.eps);
function runEpisode(g, ag, o) {
  let s = g.start, total = 0; const eps = epsilonAt(o, ag.ep);
  for (let i = 0; i < MAX_STEPS; i++) {
    const a = ag.rand() < eps ? Math.floor(ag.rand() * 4) : greedyAction(ag.q[s], ag.rand); // explore or exploit
    const t = envStep(g, s, a);
    const target = t.r + (t.done ? 0 : o.gamma * Math.max(...ag.q[t.s]));
    ag.q[s][a] += o.alpha * (target - ag.q[s][a]);                                          // learn from the surprise
    total += t.r; s = t.s; if (t.done) break;
  }
  ag.ep++; ag.returns.push(total); return total;
}
function trainAgent(g, o, seed, episodes) { const ag = newAgent(g, seed); for (let i = 0; i < episodes; i++) runEpisode(g, ag, o); return ag; }
/* follow the best known action from the start, no exploring. end: 'G' | 'T' | 'P' | 'loop' | 'lost' */
function greedyPath(g, q) {
  let s = g.start; const path = [s], seen = new Set([s]);
  for (;;) {
    if (q[s].every(v => v === 0)) return { path, end: 'lost' };
    const t = envStep(g, s, q[s].indexOf(Math.max(...q[s]))); s = t.s; path.push(s);
    if (t.done) return { path, end: g.cells[s] };
    if (seen.has(s)) return { path, end: 'loop' }; seen.add(s);
  }
}
/* train many independent agents so one lucky seed cannot fool us */
function evaluate(g, o, agents = 20, episodes = EPISODES) {
  let big = 0, avg = 0; const curve = new Array(episodes).fill(0);
  for (let s = 1; s <= agents; s++) {
    const ag = trainAgent(g, o, s * 101, episodes);
    if (greedyPath(g, ag.q).end === 'G') big++;
    avg += M.mean(ag.returns.slice(-50)) / agents;
    ag.returns.forEach((v, i) => { curve[i] += v / agents; });
  }
  return { big, avg, curve };
}
const discounted = (rewards, gamma) => rewards.reduce((sum, r, i) => sum + r * gamma ** i, 0);
/*PURE-END*/

/* ===================================================================== */
/* UI helpers                                                              */
/* ===================================================================== */
const NAMES = ['up', 'right', 'down', 'left'];
const ENDS = { G: 'the +10 prize', T: 'the +1 treat', P: 'a pit', loop: 'nowhere (walks in a loop)', lost: 'nowhere (knows nothing yet)' };
const LABEL = { G: '+10', T: '+1', P: '-5' };
const smooth = (a, w) => { let s = 0; return a.map((v, i) => { s += v; if (i >= w) s -= a[i - w]; return s / Math.min(i + 1, w); }); };
function text(g, str, x, y, color, size, bold) { g.fillStyle = color; g.font = (bold ? 'bold ' : '') + size + 'px system-ui,sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(str, x, y); g.textBaseline = 'alphabetic'; }
/* draw the grid. o = {q, path, at, known:Set} */
function drawWorld(c, grid, o) {
  const g = c.g, t = ui.theme(); ui.clear(c);
  const size = Math.min(c.w / grid.W, c.h / grid.H), x0 = (c.w - size * grid.W) / 2;
  const cx = s => x0 + (s % grid.W + .5) * size, cy = s => (Math.floor(s / grid.W) + .5) * size;
  grid.cells.forEach((k, s) => {
    const x = cx(s) - size / 2, y = cy(s) - size / 2;
    const hidden = o.known && !o.known.has(s);
    g.fillStyle = t.panel2; g.fillRect(x + 1, y + 1, size - 2, size - 2);
    if (hidden) { text(g, '?', cx(s), cy(s), t.muted, size * .3); }
    else if (k === '#') { g.fillStyle = t.muted; g.fillRect(x + 1, y + 1, size - 2, size - 2); }
    else if (k in REWARD) { g.globalAlpha = .35; g.fillStyle = REWARD[k] > 0 ? t.good : t.bad; g.fillRect(x + 1, y + 1, size - 2, size - 2); g.globalAlpha = 1; text(g, LABEL[k], cx(s), cy(s), t.text, size * .3, true); }
    else {
      if (o.q) {
        const m = Math.max(...o.q[s]), lo = Math.min(...o.q[s]), v = m > 0 ? m : lo;
        if (v) { g.globalAlpha = .1 + .5 * Math.min(1, Math.abs(v) / 10); g.fillStyle = v > 0 ? t.accent : t.bad; g.fillRect(x + 1, y + 1, size - 2, size - 2); g.globalAlpha = 1; }
        if (m > 0) { const a = o.q[s].indexOf(m), dx = MOVES[a][0], dy = MOVES[a][1], L = size * .2, ax = cx(s), ay = cy(s) - size * .08;
          g.strokeStyle = t.text; g.lineWidth = 2; g.beginPath(); g.moveTo(ax - dx * L, ay - dy * L); g.lineTo(ax + dx * L, ay + dy * L); g.lineTo(ax + dx * L - (dx - dy) * L * .6, ay + dy * L - (dy + dx) * L * .6); g.moveTo(ax + dx * L, ay + dy * L); g.lineTo(ax + dx * L - (dx + dy) * L * .6, ay + dy * L - (dy - dx) * L * .6); g.stroke();
          text(g, m.toFixed(m < 1 ? 2 : 1), cx(s), cy(s) + size * .32, t.text, Math.max(9, size * .17)); }
      }
      if (k === 'S' && !(o.q && Math.max(...o.q[s]) > 0)) text(g, 'start', cx(s), cy(s) + size * .3, t.muted, Math.max(9, size * .18));
    }
    g.strokeStyle = t.border; g.lineWidth = 1; g.strokeRect(x + .5, y + .5, size - 1, size - 1);
  });
  if (o.path && o.path.length > 1) { g.strokeStyle = t.accent2; g.lineWidth = 3; g.globalAlpha = .8; g.beginPath(); o.path.forEach((s, i) => (i ? g.lineTo(cx(s), cy(s)) : g.moveTo(cx(s), cy(s)))); g.stroke(); g.globalAlpha = 1; }
  if (o.at != null) { g.beginPath(); g.arc(cx(o.at), cy(o.at), size * .18, 0, 6.2832); g.fillStyle = t.accent2; g.fill(); g.strokeStyle = t.text; g.lineWidth = 2; g.stroke(); }
}

/* ---------- playground tab 1: you are the agent ---------- */
function manualTab(el) {
  const grid = parseGrid(MAP); const known = new Set([grid.start]); let s = grid.start, rewards = [], log = [], over = false, episodes = 1, best = null;
  el.append(h('p', { class: 'small muted' }, 'You see only what you have bumped into. Move, collect rewards, and find out what is behind each question mark. Treats and pits end the episode.'));
  const c = ui.canvas(el, 270);
  const buttons = [3, 0, 2, 1].map(a => ui.btn(NAMES[a][0].toUpperCase() + NAMES[a].slice(1), () => move(a)));
  el.append(h('div', { class: 'row' }, buttons), h('div', { class: 'row' }, ui.btn('New episode', () => reset(), 'sec'), ui.btn('Forget the map', () => { known.clear(); known.add(grid.start); episodes = 0; best = null; reset(); }, 'sec')));
  const a = ui.stat('episode', ''), b = ui.stat('steps', ''), r = ui.stat('return', ''), d = ui.stat('discounted (0.9)', ''), bs = ui.stat('best return', '');
  const out = h('div', { class: 'small' }); el.append(h('div', {}, a, b, r, d, bs), out);
  function reset() { s = grid.start; rewards = []; log = []; over = false; episodes++; show(); }
  function move(act) {
    if (over) return;
    const t = envStep(grid, s, act);
    const tx = s % grid.W + MOVES[act][0], ty = Math.floor(s / grid.W) + MOVES[act][1];
    if (tx >= 0 && tx < grid.W && ty >= 0 && ty < grid.H) known.add(ty * grid.W + tx);
    log.unshift(`step ${rewards.length + 1}: action <b>${NAMES[act]}</b> &rarr; ${t.s === s ? 'bumped, same cell' : 'moved'}, reward <b>${t.r}</b>`);
    s = t.s; rewards.push(t.r);
    if (t.done || rewards.length >= MAX_STEPS) { over = true; const total = M.sum(rewards); best = best == null ? total : Math.max(best, total); log.unshift(t.done ? '<b>Episode over.</b> Press "New episode".' : '<b>Step limit reached.</b> Press "New episode".'); }
    show();
  }
  const paint = () => drawWorld(c, grid, { known, at: s });
  function show() {
    a.set(episodes); b.set(rewards.length); r.set(M.sum(rewards)); d.set(discounted(rewards, .9).toFixed(2)); bs.set(best == null ? '-' : best);
    out.innerHTML = log.slice(0, 5).join('<br>') || 'State: you are on the start cell. Pick an action.';
    paint();
  }
  c.redraw = paint; show();
}

/* ---------- playground tab 2: watch an agent learn ---------- */
function learnTab(el) {
  const grid = parseGrid(MAP); const st = { episodes: 100, eps: .1, gamma: .9, decay: false, seed: 1 };
  const slE = ui.slider('Training episodes', { min: 0, max: EPISODES, step: 1, value: st.episodes, onInput: v => { st.episodes = v; train(); } });
  el.append(slE,
    ui.slider('Exploration (epsilon)', { min: 0, max: 1, step: .05, value: st.eps, fmt: v => v.toFixed(2), onInput: v => { st.eps = v; train(); } }),
    ui.slider('Discount (gamma)', { min: .2, max: .99, step: .01, value: st.gamma, fmt: v => v.toFixed(2), onInput: v => { st.gamma = v; train(); } }),
    h('div', { class: 'row' }, ui.toggle('Fade exploration out during training', st.decay, v => { st.decay = v; train(); }),
      ui.btn('Another agent', () => { st.seed++; train(); }, 'sec'), ui.btn('Watch its best walk', () => walk(), 'sec')));
  const c = ui.canvas(el, 300);
  const a = ui.stat('best walk reaches', ''), b = ui.stat('moves', ''), r = ui.stat('avg return, last 50', ''), e = ui.stat('epsilon now', '');
  el.append(h('div', {}, a, b, r, e), h('div', { class: 'small muted' }, 'Reward collected per episode while training (average of the last 20):'));
  const c2 = ui.canvas(el, 170);
  let ag, path, stop = null, at = null;
  const paint = () => drawWorld(c, grid, { q: ag.q, path: path.path, at });
  function paintCurve() {
    ui.clear(c2); const pts = smooth(ag.returns, 20).map((v, i) => [i + 1, v]);
    ui.plot(c2.g, { x: 0, y: 0, w: c2.w, h: c2.h, xmin: 0, xmax: EPISODES, ymin: -5, ymax: 10, yticks: 3, series: [{ pts }], xlabel: 'episode' });
  }
  function halt() { if (stop) stop(); stop = null; at = null; }
  function walk() { halt(); let i = 0; at = path.path[0]; paint(); stop = ui.every(() => { i++; if (i >= path.path.length) { halt(); paint(); return; } at = path.path[i]; paint(); }, 350); }
  function train() {
    halt(); ag = trainAgent(grid, { eps: st.eps, gamma: st.gamma, decay: st.decay, alpha: .5 }, st.seed, st.episodes); path = greedyPath(grid, ag.q);
    a.set({ G: '+10', T: '+1', P: 'pit', loop: 'a loop', lost: 'unknown' }[path.end]); a.title = ENDS[path.end];
    b.set(path.end === 'lost' ? '-' : path.path.length - 1); r.set(ag.returns.length ? M.mean(ag.returns.slice(-50)).toFixed(2) : '-');
    e.set(epsilonAt(st, st.episodes).toFixed(2)); paint(); paintCurve();
  }
  c.redraw = () => paint(); c2.redraw = paintCurve; train();
}

/* ---------- playground tab 3: compare exploration settings ---------- */
function compareTab(el) {
  const grid = parseGrid(MAP);
  const setups = [['Never explore (0)', { eps: 0 }], ['Explore 10%', { eps: .1 }], ['Explore 50%', { eps: .5 }], ['Always random (1)', { eps: 1 }], ['Fade from 1 to 0.02', { eps: 1, decay: true }]];
  const out = h('div'); let res = null;
  el.append(h('p', { class: 'small muted' }, 'For each setting, 20 independent agents train for 400 episodes. The table shows how many end up knowing the way to +10, and what they earned while still learning.'), out);
  const c = ui.canvas(el, 240);
  const paint = () => {
    ui.clear(c); if (!res) return; const t = ui.theme();
    ui.plot(c.g, { x: 0, y: 0, w: c.w, h: c.h, xmin: 0, xmax: EPISODES, ymin: -2, ymax: 10, yticks: 6, series: res.map((x, i) => ({ pts: smooth(x.curve, 20).map((v, k) => [k + 1, v]), color: t.cat[i] })), xlabel: 'episode' });
  };
  function run() {
    res = setups.map(([, o]) => evaluate(grid, Object.assign({ gamma: .9, alpha: .5 }, o)));
    const t = ui.theme(); out.innerHTML = '';
    out.append(ui.table(['Setting (line colour)', 'Agents that find +10', 'Avg return, last 50'], setups.map(([name], i) => [`<span style="display:inline-block;width:14px;height:4px;vertical-align:middle;background:${t.cat[i]}"></span> ${name}`, res[i].big + ' / 20', res[i].avg.toFixed(1)])));
    paint();
  }
  c.redraw = paint; run();
}

const play = {
  title: 'A grid world that is learned by trial and error',
  desc: 'The agent is trained for real in your browser. Try: (1) play a few episodes yourself; (2) in <b>Watch it learn</b>, keep exploration at 0.10 and slide episodes to 400: it settles for the +1 treat. Set exploration to 0.50, or turn fading on with exploration 1; (3) with fading on, drop the discount to 0.30 and see the agent prefer the nearby treat on purpose.',
  mount(el) { ui.tabs(el, [{ id: 'me', label: 'You are the agent', mount: manualTab }, { id: 'learn', label: 'Watch it learn', mount: learnTab }, { id: 'cmp', label: 'Compare exploration', mount: compareTab }], 'learn'); },
};

const exploreTask = {
  title: 'Explore enough, but not forever',
  desc: 'Twenty agents train for 400 episodes each (discount 0.9). Choose the exploration so that <b>at least 18 of 20</b> learn the way to the +10 prize <b>and</b> they average a return of <b>at least 7</b> over their last 50 training episodes.',
  hint: 'Never exploring gets stuck on the treat; always exploring learns the way but keeps wandering into trouble. Start high and fade out, or look for a middle value.',
  mount(el, { complete }) {
    const grid = parseGrid(MAP); const st = { eps: 0, decay: false };
    el.append(ui.slider('Exploration (epsilon)', { min: 0, max: 1, step: .05, value: st.eps, fmt: v => v.toFixed(2), onInput: v => { st.eps = v; run(); } }),
      h('div', { class: 'row' }, ui.toggle('Fade exploration out during training', st.decay, v => { st.decay = v; run(); })));
    const a = ui.stat('agents that find +10', ''), b = ui.stat('avg return, last 50', ''); const fb = h('div', { class: 'fb' });
    el.append(h('div', {}, a, b), fb);
    const c = ui.canvas(el, 160); let res;
    const paint = () => { ui.clear(c); ui.plot(c.g, { x: 0, y: 0, w: c.w, h: c.h, xmin: 0, xmax: EPISODES, ymin: -2, ymax: 10, yticks: 3, series: [{ pts: smooth(res.curve, 20).map((v, i) => [i + 1, v]) }, { pts: [[0, 7], [EPISODES, 7]], color: ui.theme().good, dash: [5, 4], width: 1.5 }], xlabel: 'episode' }); };
    function run() {
      res = evaluate(grid, { eps: st.eps, decay: st.decay, gamma: .9, alpha: .5 });
      a.set(res.big + ' / 20'); b.set(res.avg.toFixed(2));
      const okBig = res.big >= 18, okAvg = res.avg >= 7;
      if (okBig && okAvg) { fb.innerHTML = '<span class="good">Solved.</span> Enough exploration to discover the better prize, then mostly using what was learned.'; complete(); }
      else fb.innerHTML = `<span class="${okBig ? 'good' : 'bad'}">${okBig ? 'enough agents find +10' : 'too few agents find +10'}</span> &middot; <span class="${okAvg ? 'good' : 'bad'}">${okAvg ? 'return is high enough' : 'return below 7'}</span>`;
      paint();
    }
    c.redraw = paint; run();
  },
};
const discountTask = {
  title: 'What is a distant reward worth now?',
  desc: 'From the start, the shortest walk to the +10 prize takes 5 moves: the first four give reward 0, the fifth gives +10.',
  mount(el, { complete }) {
    Task.numeric(el, { q: '<p>With discount &gamma; = 0.8, what is the discounted return of that walk, seen from the start? (2 decimals)</p>', answer: 4.096, tol: .01, why: '10 &times; 0.8&#8308; = 4.096. The +1 treat two moves away is worth only 0.8, so this agent should prefer the long walk.', hint: 'The reward arrives on the fifth move, so it is multiplied by &gamma; four times.' }, complete);
  },
};

const LESSONS = [{
  id: 'rl-basics', title: 'Reinforcement learning basics', tagline: 'No answer key: act, see what you get, and do better next time.', time: '25 min',
  learn: `<p>In supervised learning someone shows the model the right answer for every example. In <b>reinforcement learning (RL)</b> nobody does. An <b>agent</b> acts inside an <b>environment</b> and only gets a number back, the <b>reward</b>, saying how good things just were.</p>
<p>The loop is always the same: the agent sees a <b>state</b> (its position, a game screen, a customer's context), picks an <b>action</b>, and the environment returns a new state and a reward. One run from start to finish is an <b>episode</b>. The rule the agent uses to choose actions is its <b>policy</b>.</p>
<p><b>The goal is long-term reward</b>, not the next one. The <b>return</b> adds up future rewards, usually discounted: <code>r1 + &gamma;&middot;r2 + &gamma;&sup2;&middot;r3 + ...</code> with &gamma; between 0 and 1. A small &gamma; makes an impatient agent. Rewards often arrive late, so the agent must work out which earlier action deserves the credit.</p>
<p><b>Exploration versus exploitation.</b> Should you order your favourite dish (exploit) or try a new one (explore)? An agent that only exploits keeps repeating the first thing that worked. One that only explores never benefits from what it knows. The simplest compromise is <b>&epsilon;-greedy</b>: with probability &epsilon; act at random, otherwise take the best known action, and often shrink &epsilon; over time.</p>
<p><b>How learning happens.</b> The agent in the playground keeps a table of estimates, one per state and action, and nudges each towards "reward received + &gamma; &times; best estimate of what comes next". This is <b>Q-learning</b>. Large problems replace the table with a neural network.</p>
<p>RL is powerful but data-hungry, and it optimises exactly the reward you wrote, including its loopholes.</p>`,
  example: `<p><b>How a reward travels backwards.</b> Two squares lead to a treat worth +1: <code>A &rarr; B &rarr; treat</code>. All estimates start at 0, learning rate &alpha; = 0.5, discount &gamma; = 0.9. The update is <code>Q &larr; Q + &alpha; (r + &gamma;&middot;best_next &minus; Q)</code>.</p>
<table><tr><th>Episode</th><th>Move from A to B (reward 0)</th><th>Move from B to treat (reward 1, episode ends)</th></tr>
<tr><td>1</td><td>0 + 0.5(0 + 0.9&times;0 &minus; 0) = <b>0</b></td><td>0 + 0.5(1 &minus; 0) = <b>0.5</b></td></tr>
<tr><td>2</td><td>0 + 0.5(0 + 0.9&times;0.5 &minus; 0) = <b>0.225</b></td><td>0.5 + 0.5(1 &minus; 0.5) = <b>0.75</b></td></tr>
<tr><td>3</td><td>0.225 + 0.5(0.9&times;0.75 &minus; 0.225) = <b>0.45</b></td><td>0.75 + 0.5(1 &minus; 0.75) = <b>0.875</b></td></tr></table>
<p>With more episodes the values approach <b>1</b> for B and <b>0.9</b> for A. The square next to the reward learns first; earlier squares learn from their neighbours.</p>
<p><b>Why the discount changes behaviour.</b> In the playground the treat is 2 moves from the start and the +10 prize is 5 moves. Their values at the start are <code>&gamma;&times;1</code> and <code>&gamma;&#8308;&times;10</code>. These are equal when <code>&gamma;&sup3; = 0.1</code>, so &gamma; &asymp; 0.46. Below that, walking to the small treat is the <i>correct</i> choice for the agent.</p>`,
  uses: [
    ['Games and robotics', 'Learning to play, walk or grasp, usually in a simulator where millions of failed attempts cost nothing.'],
    ['Training language models', 'Preference training and reinforcement fine-tuning reward better answers; see <a href="#/lesson/rlhf">RLHF</a>.'],
    ['Choosing what to show', 'Recommendations and notifications must try some new options to learn what works. The one-step version of this problem is called a bandit.'],
    ['Control and operations', 'Tuning cooling, scheduling or resource allocation, where each decision changes the situation the next one faces.'],
  ],
  play,
  tasks: [exploreTask, discountTask],
  quiz: [
    { q: 'How does reinforcement learning differ from supervised learning?', o: ['The agent gets rewards for what it did, not the correct action for each situation', 'It never uses numbers', 'It needs no data of any kind', 'The right answer is given before every action'], a: 0, why: 'A reward says how good the outcome was, but not which action would have been best, so the agent has to try things.' },
    { q: 'An agent with &epsilon; = 0 found a small reward early and repeats it forever. What is happening?', o: ['It exploits without exploring, so it never discovers better options', 'Its discount factor must be above 1', 'The environment stopped giving rewards', 'It has explored too much'], a: 0, why: 'Only actions that are tried can have their value learned.' },
    { q: 'You lower the discount &gamma; towards 0. The agent will:', o: ['Care mostly about immediate rewards', 'Explore more', 'Learn without an environment', 'Value distant rewards more than near ones'], a: 0, why: 'A reward k steps further away is multiplied by &gamma; k times, which shrinks quickly when &gamma; is small.' },
  ],
  recap: [
    'The loop: state, action, reward, new state. A policy chooses the actions.',
    'The aim is to maximise the return, the (discounted) sum of future rewards.',
    'Delayed rewards are spread back to earlier decisions through value estimates.',
    'Without exploration an agent gets stuck; with too much it wastes what it knows. Fading epsilon is a common compromise.',
    'The agent optimises the reward as written, so a badly designed reward gives badly designed behaviour.',
  ],
}];

let mod = LML.byId['rl'];
if (!mod) { LML.addModule({ id: 'rl', num: 12, icon: '🎮', title: 'Reinforcement learning', blurb: 'Learning by acting and getting rewards.', lessons: [] }); mod = LML.byId['rl']; }
LESSONS.forEach(l => { l.module = mod; l.idx = mod.lessons.length; l.num = mod.num + '.' + (l.idx + 1); mod.lessons.push(l); });
})();
