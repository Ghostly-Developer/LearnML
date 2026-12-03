/* Module 0: AI basics. Plain-language lessons for readers with no technical background. */
(function () {
'use strict';
const { h, ui, M, Task } = LML;

/* ===================================================================== */
/* Lesson 1: the map of AI                                                 */
/* ===================================================================== */
/* A very small learner: every word collects a vote from each marked example that contains it. */
const SKIP = ['a', 'an', 'the', 'is', 'are', 'to', 'for', 'at', 'on', 'of', 'in', 'you', 'your', 'me', 'we', 'us', 'our', 'can', 'this', 'now', 'with', 'from', 'please', 'no'];
const wordsOf = text => [...new Set((text.toLowerCase().match(/[a-z]+/g) || []).filter(w => !SKIP.includes(w)))];
function learnVotes(examples) {
  const votes = {};
  examples.forEach(([text, junk]) => wordsOf(text).forEach(w => { votes[w] = (votes[w] || 0) + (junk ? 1 : -1); }));
  return votes;
}
const scoreOf = (votes, text) => wordsOf(text).reduce((s, w) => s + (votes[w] || 0), 0);
const verdictOf = score => (score > 0 ? 'junk' : score < 0 ? 'fine' : 'not sure');
const ruleVerdict = (ruleWords, text) => (wordsOf(text).some(w => ruleWords.includes(w)) ? 'junk' : 'fine');

const STUDY = [
  ['Win a free prize today', 1], ['Team lunch moved to Friday', 0],
  ['Urgent: your parcel fee is unpaid', 1], ['Here are the notes from the meeting', 0],
  ['Click this link to claim cash', 1], ['Free coffee in the office on Friday', 0],
  ['Pay the unpaid fee or lose your parcel', 1], ['Can you review my report', 0],
  ['Cheap loans approved today', 1], ['Dinner with the family on Sunday', 0],
  ['Your account is locked, click to unlock', 1], ['The meeting report is ready', 0],
];
const EXAM = [
  ['Claim your free prize', 1], ['Your parcel is waiting, pay the fee', 1],
  ['Cheap cash loans, click here', 1], ['Account locked: click the link', 1],
  ['Free lunch for the team on Friday', 0], ['Urgent: please review the report', 0],
  ['Meeting notes are ready', 0], ['Family dinner moved to Sunday', 0],
];
const RULE_WORDS = ['free', 'prize', 'urgent', 'click', 'cash'];

const LAYERS = ['Ordinary software', 'Artificial intelligence (AI)', 'Machine learning', 'Deep learning', 'Generative AI'];
const LAYER_NOTE = ['A person wrote every step, and the job needs no judgement.', 'Any system doing a task that seems to need intelligence.', 'AI that works out its own rules from examples.', 'Machine learning that uses networks with many layers.', 'Deep learning that produces new text, pictures or sound.'];
const THINGS = [
  ['Kitchen timer', 0, 'It counts down. Nothing is decided and nothing is learned.'],
  ['Route finder that tries many roads', 1, 'It searches through options using a method people wrote. Classic AI, with no learning needed.'],
  ['House price guess from past sales', 2, 'It learns a pattern from old sales. This is often done with simple machine learning, without deep networks.'],
  ['Face unlock on a phone', 3, 'Recognising faces in camera pictures is typically done with a deep neural network. It recognises; it does not create.'],
  ['Chatbot writing a reply', 4, 'It produces new text, one small piece at a time, using a very large deep network.'],
  ['Picture made from a typed request', 4, 'It creates an image that did not exist before.'],
];

function mapTab(el) {
  const info = h('div', { class: 'callout' }, 'Pick an example above to see where it lives on the map.');
  const boxes = []; let inner = null;
  for (let i = LAYERS.length - 1; i >= 0; i--) {
    const box = h('div', { style: { border: '2px solid var(--border)', borderRadius: '10px', padding: '8px', marginTop: '6px', background: 'var(--panel)' } },
      h('div', {}, h('b', {}, LAYERS[i])), h('div', { class: 'small muted' }, LAYER_NOTE[i]), inner);
    boxes[i] = box; inner = box;
  }
  const btns = THINGS.map(([name, layer, why], k) => ui.btn(name, () => {
    boxes.forEach((b, i) => { b.style.borderColor = i === layer ? 'var(--accent)' : 'var(--border)'; b.style.background = i === layer ? 'var(--accent-soft)' : 'var(--panel)'; });
    btns.forEach((b, i) => b.classList.toggle('sec', i !== k));
    info.innerHTML = '<b>' + name + '</b>: ' + LAYERS[layer] + '. ' + why;
  }, 'sec sm'));
  el.append(h('div', { class: 'row' }, btns), info, inner, h('div', { class: 'small muted' }, 'Illustrative: these were sorted by hand, and real products often mix several kinds.'));
}

function spamTab(el) {
  const S = { rules: ['free', 'prize'], n: 2 };
  const stRules = ui.stat('your rules got right', ''), stLearn = ui.stat('learner got right', '');
  const table = h('div'); const learned = h('div', { class: 'small' });
  const toggles = RULE_WORDS.map(w => ui.toggle('"' + w + '"', S.rules.includes(w), on => { S.rules = on ? S.rules.concat(w) : S.rules.filter(x => x !== w); draw(); }));
  const sl = ui.slider('examples studied', { min: 0, max: STUDY.length, step: 1, value: S.n, onInput: v => { S.n = v; draw(); } });
  function draw() {
    const votes = learnVotes(STUDY.slice(0, S.n)); let a = 0, b = 0;
    const mark = (says, junk) => { const ok = says === (junk ? 'junk' : 'fine'); return '<span class="' + (ok ? 'good' : 'bad') + '">' + (ok ? '✓ ' : '✗ ') + says + '</span>'; };
    const rows = EXAM.map(([text, junk]) => {
      const r = ruleVerdict(S.rules, text), l = verdictOf(scoreOf(votes, text));
      if (r === (junk ? 'junk' : 'fine')) a++; if (l === (junk ? 'junk' : 'fine')) b++;
      return [text, junk ? 'junk' : 'fine', mark(r, junk), mark(l, junk)];
    });
    table.innerHTML = ''; table.append(ui.table(['New message', 'Truth', 'Rules say', 'Learner says'], rows));
    stRules.set(a + ' of ' + EXAM.length); stLearn.set(b + ' of ' + EXAM.length);
    const top = Object.entries(votes).filter(e => e[1] !== 0).sort((x, y) => Math.abs(y[1]) - Math.abs(x[1])).slice(0, 8);
    learned.innerHTML = '<b>What the learner picked up by itself:</b> ' + (top.length ? top.map(([w, v]) => '<span class="chip">' + w + ': ' + (v > 0 ? 'junk' : 'fine') + ' ' + Math.abs(v) + '</span>').join(' ') : 'nothing yet, it has seen no examples.');
  }
  el.append(h('div', { class: 'small' }, h('b', {}, 'Your rules: '), 'call a message junk if it contains any ticked word.'), h('div', { class: 'row' }, toggles),
    h('div', { class: 'small' }, h('b', {}, 'The learner: '), 'gets no rules, only messages that people already marked.'), sl, h('div', { class: 'row' }, stRules, stLearn), learned, table);
  draw();
}

const SEED_TEXT = 'the cat sat on the warm mat.\nthe dog sat on the old rug.\nthe cat chased the small ball.\nthe dog chased the red kite.\na child found the red ball in the garden.\nthe small dog slept in the warm garden.';
function followers(text) {
  const next = {};
  text.toLowerCase().split(/[.!?\n]+/).forEach(line => {
    const w = line.match(/[a-z']+/g); if (!w) return;
    const seq = ['^', ...w, '$'];
    for (let i = 0; i < seq.length - 1; i++) { const k = 'w:' + seq[i]; (next[k] = next[k] || []).push(seq[i + 1]); }
  });
  return next;
}
function writeSentence(next, r) {
  const out = []; let w = '^';
  while (out.length < 20) { const opts = next['w:' + w]; if (!opts) break; w = opts[Math.floor(r() * opts.length)]; if (w === '$') break; out.push(w); }
  return out.join(' ');
}
function writerTab(el) {
  const ta = h('textarea', { 'aria-label': 'Training sentences' }); ta.value = SEED_TEXT;
  const out = h('div'); let seed = 3;
  const run = () => {
    const next = followers(ta.value), r = M.rng(seed++), seen = ta.value.toLowerCase().split(/[.!?\n]+/).map(s => (s.match(/[a-z']+/g) || []).join(' '));
    out.innerHTML = '';
    for (let i = 0; i < 4; i++) {
      const s = writeSentence(next, r);
      out.append(h('div', { class: 'crow' }, h('div', { class: 'ct' }, s || '(type some sentences first)'), s ? h('span', { class: 'tag' }, seen.includes(s) ? 'copied from the text' : 'new sentence') : null));
    }
  };
  el.append(h('div', { class: 'small' }, 'This toy writer reads your sentences and notes which word follows which. Then it writes by picking a next word it has seen before.'), ta,
    h('div', { class: 'row' }, ui.btn('Write 4 sentences', run), ui.btn('Reset text', () => { ta.value = SEED_TEXT; seed = 3; run(); }, 'sec')), out,
    h('div', { class: 'small muted' }, 'A real toy, but not deep learning: chatbots use very large neural networks that look at far more than the last word.'));
  run();
}

/* Task 2: pick which marked examples the learner may study. */
const POOL = [
  ['Win a free prize today', 1], ['Lunch at noon tomorrow?', 0],
  ['Hot deals on shoes', 1], ['Happy birthday, see you soon', 0],
  ['Claim your cash reward', 1], ['Notes from the project meeting', 0],
  ['Cheap loans approved instantly', 1], ['Can you send the report today', 0],
  ['Account locked, click this link', 1], ['Dinner with the family on Sunday', 0],
];
const QUIZ_MAIL = [
  ['Free prize inside', 1], ['Click the link to claim your reward', 1], ['Cheap instant loans', 1],
  ['Project meeting moved to noon', 0], ['Please send the meeting notes', 0], ['Family lunch on Sunday?', 0],
];
const MAX_PICK = 5;
function teachTask(el, { complete }) {
  const picked = new Set([0, 1]);
  const count = ui.stat('examples chosen', ''), right = ui.stat('new messages right', ''), table = h('div'), msg = h('div', { class: 'fb' });
  const boxes = POOL.map(([text, junk], i) => {
    const t = ui.toggle('', picked.has(i), on => { on ? picked.add(i) : picked.delete(i); draw(); });
    t.append(h('span', {}, h('span', { class: 'tag' }, junk ? 'junk' : 'fine'), ' ', text));
    t.style.display = 'flex'; t.style.margin = '4px 0';
    return t;
  });
  function draw() {
    const votes = learnVotes([...picked].map(i => POOL[i])); let n = 0;
    const rows = QUIZ_MAIL.map(([text, junk]) => {
      const says = verdictOf(scoreOf(votes, text)), ok = says === (junk ? 'junk' : 'fine'); if (ok) n++;
      return [text, junk ? 'junk' : 'fine', '<span class="' + (ok ? 'good' : 'bad') + '">' + (ok ? '✓ ' : '✗ ') + says + '</span>'];
    });
    table.innerHTML = ''; table.append(ui.table(['New message', 'Truth', 'Learner says'], rows));
    count.set(picked.size + ' of ' + MAX_PICK + ' allowed'); right.set(n + ' of ' + QUIZ_MAIL.length);
    if (picked.size > MAX_PICK) msg.innerHTML = '<span class="bad">Too many examples.</span> Marking examples costs time, so use ' + MAX_PICK + ' at most.';
    else if (n === QUIZ_MAIL.length) { msg.innerHTML = '<span class="good">✓ All correct.</span> You taught it by choosing examples. You never wrote a rule.'; complete(); }
    else msg.innerHTML = 'Look at a wrong row. Which example shares words with that message?';
  }
  el.append(h('div', { class: 'small muted' }, 'Examples people have already marked:'), h('div', {}, boxes), h('div', { class: 'row' }, count, right), table, msg);
  draw();
}

const L1 = {
  id: 'ai-map', title: 'The map of AI', tagline: 'AI, machine learning, deep learning and generative AI: how the four fit together.', time: '15 min',
  learn: `<p>Four terms are often used as if they meant the same thing. They are better pictured as boxes, one inside another.</p>
<ul>
<li><b>Artificial intelligence (AI)</b> is the biggest box: computer systems doing tasks that seem to need intelligence, such as planning a route, playing a game or understanding speech. Some AI simply follows rules and search methods that people wrote.</li>
<li><b>Machine learning</b> sits inside AI. Instead of writing the rules, people supply examples, and the computer works out the pattern. Show it thousands of emails marked "junk" or "fine" and it learns what junk tends to look like.</li>
<li><b>Deep learning</b> sits inside machine learning. It uses <b>neural networks</b>: many simple adjustable units arranged in layers. It is especially good with messy material such as photos, sound and ordinary language, and it usually needs much more data and computing power.</li>
<li><b>Generative AI</b> is AI that <b>makes new content</b>: text, pictures, sound, video or computer code. Today's well-known examples, including chatbots and image makers, are built with deep learning. A <b>large language model</b> is the kind that works with text.</li>
</ul>
<p>The result of machine learning is called a <b>model</b>: the thing that was adjusted during <b>training</b> and is then used on new cases.</p>
<p>Why care? The names tell you what to expect. Hand-written rules behave the same way every time and can be read line by line. Learned systems can handle cases nobody wrote down, but they make mistakes, depend on their examples and are harder to explain.</p>`,
  example: `<p><b>One job, four approaches: dealing with junk email.</b></p>
<table><thead><tr><th>Approach</th><th>What people do</th><th>What the computer does</th></tr></thead><tbody>
<tr><td><b>Rules</b> (AI without learning)</td><td>Write "if it says <i>free prize</i>, it is junk"</td><td>Follows the list exactly</td></tr>
<tr><td><b>Machine learning</b></td><td>Mark many emails as junk or fine</td><td>Notices which words and signs go with junk</td></tr>
<tr><td><b>Deep learning</b></td><td>Provide far more marked emails</td><td>A layered network picks up subtler signs, such as tone and phrasing</td></tr>
<tr><td><b>Generative AI</b></td><td>Ask in plain words</td><td>Writes something new, such as a polite reply or an explanation of why a message looks suspicious</td></tr>
</tbody></table>
<p>Now a message arrives: "Your parcel is waiting, pay a small fee". Nobody wrote a rule about parcels, so the rule list lets it through. A learner that has seen marked parcel scams can catch it. Neither is certain, and a real mail service would typically combine several methods.</p>`,
  uses: [
    ['Reading a product claim', '"Powered by AI" could mean a short list of rules or a large generative model. Ask which, and what it learned from.'],
    ['Choosing a tool for a job', 'A fixed tax rule is better written as a rule. Recognising damaged goods in photos calls for deep learning.'],
    ['Following the news', 'Most recent headlines are about generative AI, which is one part of a much older and wider field.'],
    ['Talking with technical teams', 'Saying whether you need to sort, predict or create makes the first conversation much shorter.'],
  ],
  play: {
    title: 'Explore the map',
    desc: 'Try three things: (1) in <b>The map</b>, click each example and see which box lights up; (2) in <b>Rules or learning</b>, tick rule words, then slide "examples studied" from 0 to 12 and compare scores; (3) in <b>Make something new</b>, press the button, then add your own sentences.',
    mount(el) { ui.tabs(el, [{ id: 'map', label: 'The map', mount: mapTab }, { id: 'spam', label: 'Rules or learning', mount: spamTab }, { id: 'write', label: 'Make something new', mount: writerTab }]); },
  },
  tasks: [{
    title: 'Sort the systems', desc: 'Pick the best description for each system. "Learned" here means it worked out the pattern from examples.',
    mount(el, { complete }) {
      Task.classify(el, { cats: ['Ordinary software', 'AI with hand-written rules', 'Learned: sorts or predicts', 'Generative AI'], items: [
        ['An alarm clock that rings at the time you set.', 0, 'It does exactly one fixed thing; no judgement involved.'],
        ['A game opponent that looks many moves ahead, using scoring rules written by expert players.', 1, 'It acts cleverly, but people wrote the rules and nothing is learned from examples.'],
        ['A junk filter that studied millions of emails people had marked.', 2, 'The pattern came from examples, and it sorts messages.'],
        ['A symptom checker that follows 300 "if this, then ask that" rules written by nurses.', 1, 'Expert knowledge typed in as rules: a classic kind of AI.'],
        ['A tool that writes a first draft of a letter from a one-line request.', 3, 'It produces new text.'],
        ['A shop system that forecasts next week\'s bread sales from past sales and weather.', 2, 'It learns from past records and predicts a number.'],
        ['A service that paints a new picture from your description.', 3, 'It creates new content.'],
        ['A spreadsheet that adds up a column of prices.', 0, 'Plain arithmetic that a person set up.'],
      ] }, complete);
    },
  }, {
    title: 'Teach the filter', desc: `The learner knows nothing until you show it examples. Choose <b>at most ${MAX_PICK}</b> marked examples so that it gets <b>all ${QUIZ_MAIL.length}</b> new messages right.`,
    hint: 'An example only helps if it shares a meaningful word with a new message. Birthday and shoe messages share none. Besides prizes, look for loans and for claiming or clicking. For the fine messages, look for meetings and for lunch or family.',
    mount: teachTask,
  }],
  quiz: [
    { q: 'Which statement is correct?', o: ['Machine learning and AI are two separate fields', 'Deep learning is one kind of machine learning, which is one kind of AI', 'All AI is generative AI', 'Generative AI came before AI'], a: 1, why: 'Picture nested boxes: AI contains machine learning, which contains deep learning.' },
    { q: 'What mainly makes machine learning different from hand-written rules?', o: ['It never makes mistakes', 'It only works on pictures', 'The pattern is worked out from examples instead of being typed in by a person', 'It does not need a computer'], a: 2, why: 'People supply examples; the computer adjusts itself to match them.' },
    { q: 'Which of these is generative AI?', o: ['A system that writes a new product description', 'A system that labels a photo "cat" or "dog"', 'A timer', 'A rule that blocks emails containing one word'], a: 0, why: 'Generative AI creates new content; sorting into labels does not.' },
  ],
  recap: ['AI is the widest term; machine learning is inside it; deep learning is inside machine learning.', 'Generative AI makes new content, and today it is built with deep learning.', 'Rules are written by people; learned patterns come from examples.', 'A learned system is only as good as its examples, and it can be wrong.', 'Not every problem needs the newest kind: use the simplest one that does the job.'],
};

/* ===================================================================== */
/* Lesson 2: a short history of AI                                         */
/* ===================================================================== */
const MILESTONES = [
  [1950, 'Turing asks if machines can think', 'Idea', 'Alan Turing proposes a test: can a machine hold a written conversation well enough that a judge cannot reliably tell it from a person?'],
  [1956, 'The field gets its name', 'Idea', 'A summer workshop at Dartmouth College gathers researchers. Its proposal, written in 1955, introduced the phrase "artificial intelligence".'],
  [1958, 'The perceptron', 'Learning', 'Frank Rosenblatt describes a simple artificial "neuron" network that adjusts itself from examples.'],
  [1959, 'A checkers program that improves', 'Learning', 'Arthur Samuel publishes work on a program that learns to play checkers better, and helps make the phrase "machine learning" popular.'],
  [1966, 'ELIZA chats', 'Rules', 'Joseph Weizenbaum describes a program that holds a simple conversation by matching keywords and rearranging your words. Some people felt it understood them. It did not.'],
  [1969, 'Limits are shown', 'Setback', 'Minsky and Papert\'s book "Perceptrons" shows that the simplest single-layer networks cannot solve some basic problems.'],
  [1974, 'First "AI winter"', 'Setback', 'Promises had run far ahead of results. After critical reviews, including Britain\'s 1973 Lighthill report, funding shrinks until about 1980.'],
  [1980, 'Expert systems at work', 'Rules', 'Programs full of expert-written "if this, then that" rules spread in business. One, XCON, helped a computer maker configure orders.'],
  [1986, 'A better way to train networks', 'Learning', 'Rumelhart, Hinton and Williams popularise "backpropagation", a method for adjusting networks with several layers.'],
  [1987, 'Second "AI winter"', 'Setback', 'The market for special AI computers collapses, and large rule collections prove costly to maintain. Enthusiasm and money fade again.'],
  [1997, 'Deep Blue beats the chess champion', 'Search', 'IBM\'s computer defeats Garry Kasparov in a six-game match, checking around 200 million positions each second.'],
  [2012, 'Deep learning breaks through', 'Learning', 'A deep neural network called AlexNet, trained on over a million labelled pictures using graphics chips, wins a major image-recognition contest by a wide margin.'],
  [2016, 'AlphaGo beats a Go master', 'Learning', 'DeepMind\'s program wins 4 games to 1 against Lee Sedol, combining deep networks, practice games and search.'],
  [2017, 'The transformer', 'Learning', 'Researchers at Google publish a network design built around "attention". Most large language models today descend from it.'],
  [2020, 'Very large language models', 'Language', 'GPT-3, with 175 billion adjustable settings, shows that one large text model can attempt many tasks from a few examples.'],
  [2022, 'ChatGPT reaches the public', 'Language', 'A chat window put in front of a language model, released on 30 November 2022, brings this kind of AI to a very wide audience. Image generators spread the same year.'],
  [2024, 'Nobel Prizes touch AI', 'Language', 'The physics prize honours early neural network work by Hopfield and Hinton. Half of the chemistry prize goes to Hassabis and Jumper for predicting protein shapes with AI.'],
];
const KIND_COLOR = { Idea: 'var(--c6)', Rules: 'var(--c2)', Search: 'var(--c4)', Learning: 'var(--c1)', Language: 'var(--c3)', Setback: 'var(--muted)' };

function timelineTab(el) {
  const S = { i: 0 };
  const years = MILESTONES.map(([y, name, kind], i) => {
    const btn = ui.btn(String(y), () => go(i), 'sec sm');
    btn.title = name; btn.setAttribute('aria-label', y + ': ' + name); btn.style.borderBottom = '4px ' + (kind === 'Setback' ? 'dashed ' : 'solid ') + KIND_COLOR[kind];
    return btn;
  });
  const legend = h('div', { class: 'row small muted' }, Object.entries(KIND_COLOR).map(([kind, color]) => h('span', {}, h('span', { style: { display: 'inline-block', width: '14px', borderTop: '4px ' + (kind === 'Setback' ? 'dashed ' : 'solid ') + color, verticalAlign: 'middle', marginRight: '5px' } }), kind)));
  const card = h('div', { class: 'card', style: { margin: '10px 0' }, 'aria-live': 'polite' });
  const sl = ui.slider('move through time', { min: 0, max: MILESTONES.length - 1, step: 1, value: 0, fmt: v => String(MILESTONES[v][0]), onInput: v => go(v) });
  function go(i) {
    S.i = M.clamp(i, 0, MILESTONES.length - 1); const [y, name, kind, text] = MILESTONES[S.i]; sl.set(S.i);
    years.forEach((d, k) => { d.style.outline = k === S.i ? '2px solid var(--text)' : 'none'; d.style.opacity = k <= S.i ? '1' : '.5'; });
    card.innerHTML = '<h3>' + y + ': ' + name + '</h3><p><span class="tag">' + kind + '</span></p><p style="margin:0">' + text + '</p>';
  }
  el.append(h('div', { class: 'row', style: { gap: '6px' } }, years), legend, sl, h('div', { class: 'row' }, ui.btn('◀ Earlier', () => go(S.i - 1), 'sec'), ui.btn('Later ▶', () => go(S.i + 1))), card);
  go(0);
}

/* The stone game: take 1, 2 or 3 stones in turn; whoever takes the last stone wins. */
function lookAhead(stones, counter) {
  counter.n++; let win = 0;
  for (let k = 1; k <= 3 && k <= stones; k++) { if (!lookAhead(stones - k, counter) && !win) win = k; }
  return win; // a winning number of stones to take, or 0 if every choice loses
}
const newBoxes = n => Array.from({ length: n + 1 }, (_, s) => [3, 3, 3].slice(0, Math.min(3, s)));
const drawBead = (box, r) => M.sample(box.map(b => b / M.sum(box)), r) + 1;
const favourite = box => M.argmax(box) + 1;
function practise(boxes, games, r) {
  const n = boxes.length - 1;
  for (let g = 0; g < games; g++) {
    let s = 1 + Math.floor(r() * n), turn = 0, winner = 0; const used = [[], []];
    while (s > 0) { const k = drawBead(boxes[s], r); used[turn].push([s, k]); s -= k; winner = turn; turn = 1 - turn; }
    used[winner].forEach(([p, k]) => { boxes[p][k - 1] += 3; });
    used[1 - winner].forEach(([p, k]) => { boxes[p][k - 1] = Math.max(1, boxes[p][k - 1] - 1); });
  }
}
const skillOf = boxes => { let good = 0, all = 0; for (let s = 1; s < boxes.length; s++) if (s % 4) { all++; if (favourite(boxes[s]) === s % 4) good++; } return [good, all]; };

function gameTab(el) {
  const N = 11; const r = M.rng(11);
  const S = { who: 'rules', stones: N, boxes: newBoxes(N), games: 0, over: false };
  const pile = h('div', { style: { fontSize: '1.5rem', letterSpacing: '4px', minHeight: '2.2em', wordBreak: 'break-all' }, 'aria-live': 'polite' });
  const say = h('div', { class: 'callout' }), learnBox = h('div');
  const who = ui.seg([['rules', 'Rule follower'], ['search', 'Searcher'], ['learn', 'Learner']], S.who, v => { S.who = v; reset(); });
  const takes = [1, 2, 3].map(k => ui.btn('You take ' + k, () => move(k)));
  function reply(s) {
    if (S.who === 'rules') return [s <= 3 ? s : 1, 'Its rule: "take everything if you can, otherwise take 1".'];
    if (S.who === 'search') { const c = { n: 0 }, w = lookAhead(s, c); return [w || 1, 'It looked at ' + c.n.toLocaleString('en-US') + ' possible positions' + (w ? ' and found a winning move.' : ' and found no winning move.')]; }
    return [favourite(S.boxes[s]), 'It picked the choice with the most beads after ' + S.games + ' practice games.'];
  }
  function move(k) {
    if (S.over || k > S.stones) return;
    S.stones -= k;
    if (!S.stones) { S.over = true; say.innerHTML = '<b>You took the last stone. You win!</b>'; return draw(); }
    const [c, how] = reply(S.stones); S.stones -= c; S.over = !S.stones;
    say.innerHTML = 'You took ' + k + '. The computer took <b>' + c + '</b>. ' + how + (S.over ? ' <b>It took the last stone and wins.</b>' : '');
    draw();
  }
  function reset() { S.stones = N; S.over = false; say.innerHTML = 'Take 1, 2 or 3 stones. Whoever takes the <b>last</b> stone wins. You start.'; draw(); }
  function draw() {
    pile.textContent = '●'.repeat(S.stones) || '(empty)';
    takes.forEach((b, i) => { b.disabled = S.over || i + 1 > S.stones; });
    learnBox.style.display = S.who === 'learn' ? '' : 'none'; searchBox.style.display = S.who === 'search' ? '' : 'none';
    const [good, all] = skillOf(S.boxes);
    table.innerHTML = '';
    table.append(ui.table(['Stones left', 'Beads: take 1 / 2 / 3', 'Favourite', 'Best possible'], S.boxes.slice(1).map((b, i) => [i + 1, b.join(' / '), favourite(b), (i + 1) % 4 ? (i + 1) % 4 : 'no winning move'])));
    skill.set(good + ' of ' + all); played.set(String(S.games));
  }
  const table = h('div'), skill = ui.stat('positions it plays perfectly', ''), played = ui.stat('practice games', '');
  const train = n => { practise(S.boxes, n, r); S.games += n; reset(); };
  const cost = ui.stat('positions to look at', '');
  const grow = n => { const c = { n: 0 }; lookAhead(n, c); cost.set(c.n.toLocaleString('en-US')); };
  const searchBox = h('div', {}, h('div', { class: 'small' }, 'The searcher tries every move, every reply, and so on to the end. See how fast that grows as the pile gets bigger:'),
    ui.slider('pile size to search', { min: 3, max: 21, step: 1, value: N, onInput: grow }), cost);
  grow(N);
  learnBox.append(h('div', { class: 'small', html: 'The learner has one box of beads for each pile size. To move, it draws a bead. After a practice game against itself, the winner\'s choices get extra beads and the loser\'s lose one.' }),
    h('div', { class: 'row' }, ui.btn('Practise 10 games', () => train(10)), ui.btn('Practise 500 games', () => train(500)), ui.btn('Forget everything', () => { S.boxes = newBoxes(N); S.games = 0; reset(); }, 'sec')),
    h('div', { class: 'row' }, played, skill), table);
  el.append(h('div', { class: 'row' }, h('span', { class: 'small muted' }, 'Opponent:'), who), pile, h('div', { class: 'row' }, takes, ui.btn('New game', reset, 'sec')), say, searchBox, learnBox);
  reset();
}

const L2 = {
  id: 'ai-history', title: 'A short history of AI', tagline: 'From hand-written rules and searching to neural networks and chatbots.', time: '20 min',
  learn: `<p>AI did not appear suddenly. It is a field more than seventy years old, with bursts of excitement, disappointments and slow progress in between.</p>
<ul>
<li><b>Beginnings (1950s).</b> Alan Turing asked how we might judge whether a machine thinks. The name "artificial intelligence" came with a 1956 workshop at Dartmouth College.</li>
<li><b>Rules and search.</b> Much early AI relied on people writing down knowledge as rules, and on computers <b>searching</b> through many possible moves. <b>Expert systems</b>, large collections of rules from specialists, reached businesses around 1980.</li>
<li><b>AI winters.</b> When results fell short of promises, interest and funding dropped, notably in the mid 1970s and again from the late 1980s.</li>
<li><b>Learning from data.</b> The idea of learning was there from the start, and it grew steadily. Instead of writing every rule, people let programs adjust themselves using examples.</li>
<li><b>Deep learning (from about 2012).</b> <b>Neural networks</b> with many layers began to win clearly, helped by three things together: far more data, faster chips and better training methods.</li>
<li><b>Large language models.</b> After the <b>transformer</b> design of 2017, models trained on enormous amounts of text became capable writers. ChatGPT brought them to the public in late 2022. Since then, work has spread to models that handle pictures and sound, spend more effort reasoning, and use tools to carry out tasks.</li>
</ul>
<p>Older ideas did not vanish. Route finders still search, tax software still follows rules, and many predictions still come from fairly simple learning methods. The history is less a line of replacements than a growing toolbox.</p>`,
  example: `<p><b>One wish, three eras: "tell me whether this photo shows a cat".</b></p>
<table><thead><tr><th>Approach</th><th>How it was attempted</th><th>Where it struggles</th></tr></thead><tbody>
<tr><td><b>Rules</b></td><td>People describe a cat: two pointed ears, whiskers, a tail.</td><td>A cat curled up, seen from behind or in poor light breaks the description. Even "find the ear" is hard to write down.</td></tr>
<tr><td><b>Learning with chosen clues</b></td><td>People decide what to measure, such as edges and colour patches. A program learns which measurements go with cats.</td><td>It can only be as good as the measurements people thought of.</td></tr>
<tr><td><b>Deep learning</b></td><td>A many-layered network gets raw pictures with labels and builds its own clues.</td><td>It needs many pictures and much computing power, and it is hard to explain why it said "cat".</td></tr>
</tbody></table>
<p>The pattern to notice: step by step, <b>people write less of the answer and the data supplies more of it</b>. That is a gain in flexibility and a loss in easy explanation.</p>`,
  uses: [
    ['Judging new announcements', 'Past booms ended when promises outran results. It is reasonable to ask what has actually been shown to work.'],
    ['Understanding older systems', 'Many systems in banks, factories and public services still run on written rules. They are AI history that is still at work.'],
    ['Picking an approach', 'Search suits puzzles and planning, rules suit clear policies, and learning suits messy inputs such as images and speech.'],
    ['Explaining AI to others', 'Saying "this part follows rules, that part learned from examples" is clearer than calling everything intelligent.'],
  ],
  play: {
    title: 'Travel through time, then play three kinds of machine',
    desc: 'In <b>Timeline</b>, drag the slider from 1950 onwards and find the two winters. In <b>Three kinds of player</b>, beat the Rule follower, then try the Searcher, then train the Learner and watch its boxes change.',
    mount(el) { ui.tabs(el, [{ id: 'time', label: 'Timeline', mount: timelineTab }, { id: 'game', label: 'Three kinds of player', mount: gameTab }]); },
  },
  tasks: [{
    title: 'Put history in order', desc: 'Use the arrows to arrange these from earliest (top) to latest (bottom).',
    mount(el, { complete }) {
      Task.order(el, { items: [
        'Turing proposes a conversation test for machines',
        'A Dartmouth workshop gives "artificial intelligence" its name',
        'ELIZA holds simple conversations using keyword rules',
        'Expert systems full of written rules spread in business',
        'Deep Blue beats the world chess champion',
        'A deep network wins a major picture-recognition contest by a wide margin',
        'ChatGPT is released to the public',
      ], why: 'Roughly 1950, 1956, 1966, 1980, 1997, 2012 and 2022.' }, complete);
    },
  }, {
    title: 'Which approach is it?', desc: 'Where does most of the know-how come from in each case?',
    mount(el, { complete }) {
      Task.classify(el, { cats: ['Written rules', 'Search through options', 'Learned from data or practice'], items: [
        ['ELIZA: spots keywords in your sentence and fills a prepared reply.', 0, 'A person wrote every pattern and reply.'],
        ['A puzzle solver that tries each possible move, and the moves after it, until it finds a way out.', 1, 'Its strength comes from exploring many possibilities.'],
        ['A matchbox machine that adds beads to choices that led to winning.', 2, 'Practice changes how it behaves.'],
        ['A system with hundreds of "if the patient has this and that, then consider this" statements typed in from specialists.', 0, 'This is an expert system.'],
        ['A network that learned to name objects by studying a large collection of labelled photos.', 2, 'The labelled examples supplied the know-how.'],
        ['A route planner that explores many roads from your start until it finds a short way to the goal.', 1, 'It searches the possible routes.'],
      ] }, complete);
    },
  }],
  quiz: [
    { q: 'What is an "AI winter"?', o: ['AI software that only runs in cold rooms', 'A period when interest and funding fell after promises were not met', 'The first public chatbot', 'A kind of neural network'], a: 1, why: 'There were notable ones in the mid 1970s and from the late 1980s.' },
    { q: 'Which three things came together to make deep learning take off around 2012?', o: ['Cheaper screens, faster printers and longer cables', 'More data, faster chips and better training methods', 'New laws, more rules and smaller computers', 'The end of all earlier AI methods'], a: 1, why: 'None of the three was enough alone.' },
    { q: 'What happened to rules and search once learning methods became popular?', o: ['They were banned', 'They stopped working', 'They are still widely used, often alongside learned parts', 'They turned into language models'], a: 2, why: 'New methods add to the toolbox; they do not empty it.' },
  ],
  recap: ['The name "artificial intelligence" dates from the mid 1950s.', 'Early AI leaned on written rules and search; learning from examples was explored from the start and later took the lead.', 'Excitement has twice been followed by an "AI winter".', 'Deep learning surged around 2012, and the transformer of 2017 led to today\'s large language models.', 'Older methods are still in daily use.'],
};

const LESSONS = [L1, L2];
let mod = LML.byId['basics'];
if (!mod) { LML.addModule({ id: 'basics', num: 0, icon: '🌱', title: 'AI basics', blurb: 'The main ideas of AI and machine learning in plain words.', lessons: [] }); mod = LML.byId['basics']; }
LESSONS.forEach(l => { l.module = mod; l.idx = mod.lessons.length; l.num = mod.num + '.' + (l.idx + 1); mod.lessons.push(l); });
})();
