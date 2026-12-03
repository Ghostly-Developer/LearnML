/* Beginner layer: plain-English content, animated stories, simple self-check, celebrations. */
(function () {
'use strict';
const { h, ui, M, store } = LML;
const reduced = () => !!(window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches);

/* LML.addSimple(lessonId, {
     hook: 'one plain sentence',  like: ['emoji', 'everyday analogy (HTML)'],
     cast: [[id, emoji, label], ...2-5],  story: [[caption, fromId, toId, itemEmoji, speechBubble?], ...],
     why: 'why a normal person should care',  words: [[term, plain meaning], ...],
     try: 'plain instructions for the playground',  check: [question, [correct, wrong, wrong], why] }) */
LML.simple = {};
LML.addSimple = (id, d) => { LML.simple[id] = d; };

/* ---------- animated story ---------- */
ui.story = (cast, steps, o = {}) => {
  const n = cast.length; const X = i => (i + 0.5) / n * 100; const idx = {}; cast.forEach((c, i) => { idx[c[0]] = i; });
  const actors = cast.map(([, emoji, label], i) => h('div', { class: 'actor', style: { left: X(i) + '%', width: Math.min(24, 96 / n) + '%' } }, h('div', { class: 'face' }, emoji), h('div', { class: 'aname' }, label)));
  const token = h('div', { class: 'token' }); const bubble = h('div', { class: 'bubble' });
  const stage = h('div', { class: 'stage', 'aria-hidden': 'true' }, h('div', { class: 'floor' }), actors, token, bubble);
  const cap = h('div', { class: 'cap', 'aria-live': 'polite' }); const count = h('span', { class: 'muted small' });
  const dots = steps.map((_, i) => h('button', { class: 'dotbtn', type: 'button', 'aria-label': 'Step ' + (i + 1), onclick: () => { stop(); show(i); } }));
  const playBtn = ui.btn('▶ Play', () => (timer ? stop() : play()));
  let cur = 0, timer = null, bubbleTimer = null, anim = null;
  function show(i) {
    cur = M.clamp(i, 0, steps.length - 1); const [text, from, to, item, say] = steps[cur];
    const a = idx[from] != null ? idx[from] : 0, b = idx[to] != null ? idx[to] : a;
    actors.forEach((el, k) => { el.className = 'actor' + (k === a || k === b ? ' on' : ''); });
    cap.textContent = text; cap.classList.remove('pop'); void cap.offsetWidth; cap.classList.add('pop');
    count.textContent = 'Step ' + (cur + 1) + ' of ' + steps.length;
    dots.forEach((d, k) => d.classList.toggle('on', k === cur));
    clearTimeout(bubbleTimer); bubble.className = 'bubble'; if (anim) anim.cancel();
    token.textContent = item || ''; token.style.left = X(b) + '%'; token.style.top = a === b ? '26%' : '58%';
    token.className = 'token' + (item ? ' show' : '') + (a === b ? ' float' : '');
    const speak = () => { actors[b].classList.add('hit'); if (say) { bubble.textContent = say; bubble.style.left = M.clamp(X(b), 22, 78) + '%'; bubble.className = 'bubble show'; } };
    if (a === b) { actors[a].classList.add('think'); speak(); }
    else if (item && token.animate && !reduced()) {
      anim = token.animate([{ left: X(a) + '%', top: '58%', transform: 'translate(-50%,-50%) scale(.8)' }, { left: (X(a) + X(b)) / 2 + '%', top: '12%', transform: 'translate(-50%,-50%) scale(1.35) rotate(10deg)' }, { left: X(b) + '%', top: '58%', transform: 'translate(-50%,-50%) scale(1)' }], { duration: 1300, easing: 'ease-in-out' });
      bubbleTimer = setTimeout(speak, 1250);
    } else speak();
  }
  function tick() { const wait = 2600 + steps[cur][0].length * 28; timer = setTimeout(() => { if (cur >= steps.length - 1) { stop(); playBtn.textContent = '↻ Replay'; return; } show(cur + 1); tick(); }, wait); }
  function play() { clearTimeout(timer); if (cur >= steps.length - 1) show(0); else show(cur); playBtn.textContent = '⏸ Pause'; tick(); }
  function stop() { clearTimeout(timer); timer = null; playBtn.textContent = '▶ Play'; }
  const el = h('div', { class: 'story' }, stage, cap,
    h('div', { class: 'row storyctl' }, ui.btn('◀ Back', () => { stop(); show(cur - 1); }, 'sec'), playBtn, ui.btn('Next ▶', () => { stop(); show(cur + 1); }, 'sec'), h('span', { class: 'dots' }, dots), count));
  show(0);
  let io = null;
  if (o.autoplay !== false && 'IntersectionObserver' in window && !reduced()) {
    io = new IntersectionObserver(es => { if (es.some(e => e.intersectionRatio > 0.6)) { io.disconnect(); if (!timer) play(); } }, { threshold: [0.7] }); io.observe(stage);
  }
  LML.onCleanup(() => { clearTimeout(timer); clearTimeout(bubbleTimer); io && io.disconnect(); });
  return el;
};

/* ---------- plain-English pieces of a lesson ---------- */
LML.plainStory = l => {
  const s = l.simple;
  return h('div', {},
    h('p', { class: 'hook', html: s.hook }),
    h('div', { class: 'analogy' }, h('div', { class: 'aicon' }, s.like[0]), h('div', {}, h('div', { class: 'alabel' }, 'Think of it like this'), h('div', { html: s.like[1] }))),
    h('h3', {}, 'Watch how it works'), ui.story(s.cast, s.story),
    s.why ? h('div', { class: 'callout good', html: '<b>Why it matters to you:</b> ' + s.why }) : null);
};
LML.plainWords = l => h('div', { class: 'usegrid' }, (l.simple.words || []).map(w => h('button', { class: 'flip', type: 'button', onclick: e => e.currentTarget.classList.toggle('open') }, h('b', {}, w[0]), h('span', { class: 'tap' }, 'tap to explain'), h('span', { class: 'mean', html: w[1] }))));
/* one friendly question; calls onOk() when answered correctly */
LML.buildCheck = (l, onOk) => {
  const [q, opts, why] = l.simple.check; const seed = [...l.id].reduce((a, c) => a * 31 + c.charCodeAt(0), 7) >>> 0;
  const order = M.shuffle(opts.map((_, i) => i), M.rng(seed)); const box = h('div', { class: 'task' });
  const body = h('div'); box.append(h('div', { class: 'thead' }, h('h3', {}, 'Did it click?')), body);
  LML.Task.quiz(body, [{ q, o: order.map(i => opts[i]), a: order.indexOf(0), why }], () => { box.classList.add('done'); onOk(); });
  return box;
};

/* ---------- celebration ---------- */
LML.celebrate = () => {
  if (reduced() || !document.body.animate) return;
  const colors = ui.theme().cat;
  for (let i = 0; i < 28; i++) {
    const p = h('div', { class: 'confetti', style: { background: colors[i % colors.length] } }); document.body.append(p);
    const x = Math.random() * 100;
    const a = p.animate([{ transform: 'translate(0,-40px) rotate(0)', left: x + 'vw', opacity: 1 }, { transform: `translate(${(Math.random() - .5) * 200}px,105vh) rotate(${Math.random() * 720}deg)`, left: x + 'vw', opacity: .2 }], { duration: 1600 + Math.random() * 1400, easing: 'cubic-bezier(.3,.6,.6,1)' });
    a.onfinish = () => p.remove(); setTimeout(() => p.remove(), 3500);
  }
};

/* home page animation: how a chatbot answers */
LML.homeStory = () => ui.story([['you', '🧑', 'You'], ['app', '📱', 'The app'], ['lib', '🗄️', 'Documents'], ['ai', '🤖', 'AI model']], [
  ['You ask a question in everyday words.', 'you', 'app', '❓', '"How many holidays do I get?"'],
  ['The app looks for pages that talk about holidays.', 'app', 'lib', '🔎', 'Searching…'],
  ['It picks the most useful page.', 'lib', 'app', '📄', 'Found: Leave policy'],
  ['It hands the question AND that page to the AI.', 'app', 'ai', '📨', '"Answer using this page"'],
  ['The AI writes an answer one small piece at a time.', 'ai', 'ai', '✍️', 'You… get… 25… days'],
  ['You get an answer you can check. By the end of this course you will know every step.', 'ai', 'you', '💬', '"25 days a year."'],
]);
})();
