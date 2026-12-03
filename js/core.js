/* AI Engineer Academy — core: router, UI kit, math, plot, task components. No dependencies. */
(function () {
'use strict';
const LML = (window.LML = { modules: [], byId: {}, flat: [], pages: {} });

/* ---------- DOM helper ---------- */
function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  if (attrs != null && (typeof attrs !== 'object' || attrs.nodeType || Array.isArray(attrs))) { kids.unshift(attrs); attrs = null; }
  if (attrs) for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
    else if (k === 'html') el.innerHTML = v;
    else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
    else if (v === true) el.setAttribute(k, '');
    else el.setAttribute(k, v);
  }
  for (const c of kids.flat(Infinity)) { if (c == null || c === false) continue; el.append(c.nodeType ? c : String(c)); }
  return el;
}
LML.h = h;
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
LML.esc = esc;

/* ---------- storage (falls back to memory) ---------- */
const mem = {};
const store = {
  get(k, d) { try { const v = localStorage.getItem('lml.' + k); if (v != null) return JSON.parse(v); } catch (e) {} return k in mem ? mem[k] : d; },
  set(k, v) { mem[k] = v; try { localStorage.setItem('lml.' + k, JSON.stringify(v)); } catch (e) {} },
  del(k) { delete mem[k]; try { localStorage.removeItem('lml.' + k); } catch (e) {} },
};
LML.store = store;

/* ---------- math ---------- */
const M = {
  clamp: (x, a, b) => Math.min(b, Math.max(a, x)),
  sum: a => a.reduce((p, c) => p + c, 0),
  mean: a => a.reduce((p, c) => p + c, 0) / (a.length || 1),
  dot: (a, b) => a.reduce((s, x, i) => s + x * b[i], 0),
  norm: a => Math.sqrt(M.dot(a, a)),
  cos(a, b) { const d = M.norm(a) * M.norm(b); return d ? M.dot(a, b) / d : 0; },
  softmax(a, T = 1) {
    const m = Math.max(...a); const e = a.map(x => Math.exp((x - m) / T)); const s = M.sum(e); return e.map(x => x / s);
  },
  sigmoid: x => 1 / (1 + Math.exp(-x)),
  argmax: a => a.reduce((b, x, i) => (x > a[b] ? i : b), 0),
  /* seedable PRNG (mulberry32): const r = M.rng(42); r() -> [0,1) */
  rng(seed) {
    let t = seed >>> 0;
    return function () { t += 0x6D2B79F5; let r = Math.imul(t ^ (t >>> 15), 1 | t); r ^= r + Math.imul(r ^ (r >>> 7), 61 | r); return ((r ^ (r >>> 14)) >>> 0) / 4294967296; };
  },
  randn(r = Math.random) { let u = 0; while (!u) u = r(); const v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); },
  /* sample an index from a probability array */
  sample(p, r = Math.random) { let x = r(), c = 0; for (let i = 0; i < p.length; i++) { c += p[i]; if (x < c) return i; } return p.length - 1; },
  shuffle(a, r = Math.random) { a = a.slice(); for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; },
  fmt: (x, d = 2) => (Number.isFinite(x) ? (+x.toFixed(d)).toString() : String(x)),
  pct: (x, d = 0) => (x * 100).toFixed(d) + '%',
  money: (x, d = 2) => '$' + Number(x).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d }),
};
LML.M = M;

/* ---------- cleanup registry (timers, listeners) ---------- */
let cleanups = [];
LML.onCleanup = fn => cleanups.push(fn);
function runCleanups() { cleanups.forEach(f => { try { f(); } catch (e) {} }); cleanups = []; }
const ui = {};
LML.ui = ui;
/* ui.every(fn, ms) -> stop(); auto-stopped on navigation */
ui.every = (fn, ms) => { const id = setInterval(fn, ms); const stop = () => clearInterval(id); LML.onCleanup(stop); return stop; };
/* ui.raf(fn) runs fn each animation frame until fn returns false; returns stop() */
ui.raf = fn => { let on = true; const loop = () => { if (!on) return; if (fn() === false) { on = false; return; } requestAnimationFrame(loop); }; requestAnimationFrame(loop); const stop = () => { on = false; }; LML.onCleanup(stop); return stop; };

/* ---------- theme colours (read from CSS vars so canvases follow light/dark) ---------- */
ui.theme = () => {
  const cs = getComputedStyle(document.documentElement); const g = n => cs.getPropertyValue(n).trim() || '#888';
  return { bg: g('--bg'), panel: g('--panel'), panel2: g('--panel2'), text: g('--text'), muted: g('--muted'), border: g('--border'), accent: g('--accent'), accent2: g('--accent2'), good: g('--good'), bad: g('--bad'), warn: g('--warn'), cat: ['--c1', '--c2', '--c3', '--c4', '--c5', '--c6'].map(g) };
};

/* ---------- controls ---------- */
ui.btn = (text, fn, cls = '') => h('button', { class: 'btn ' + cls, onclick: fn }, text);
/* ui.slider('Label', {min,max,step,value,fmt,onInput}) -> element with .get() / .set(v) */
ui.slider = (label, o) => {
  const fmt = o.fmt || (v => String(+v.toFixed(3)));
  const val = h('span', { class: 'val' }, fmt(o.value));
  const inp = h('input', { type: 'range', min: o.min, max: o.max, step: o.step || 1 });
  inp.value = o.value;
  const el = h('label', { class: 'ctrl' }, h('span', { class: 'lbl' }, label), inp, val);
  inp.addEventListener('input', () => { val.textContent = fmt(+inp.value); o.onInput && o.onInput(+inp.value); });
  el.get = () => +inp.value;
  el.set = v => { inp.value = v; val.textContent = fmt(+inp.value); };
  return el;
};
/* ui.seg(['A','B'] or [[value,label],...], initialValue, onChange(value)) -> element with .value and .set(v) */
ui.seg = (opts, value, onchange) => {
  const items = opts.map(o => (Array.isArray(o) ? o : [o, o]));
  const el = h('div', { class: 'seg' });
  el.value = value;
  const btns = items.map(([v, l]) => h('button', { type: 'button', onclick: () => el.set(v) }, l));
  btns.forEach(b => el.append(b));
  el.set = (v, silent) => { el.value = v; btns.forEach((b, i) => b.classList.toggle('on', items[i][0] === v)); if (!silent && onchange) onchange(v); };
  el.set(value, true);
  return el;
};
/* ui.toggle('label', checked, onChange(bool)) -> label element with .get()/.set() */
ui.toggle = (label, checked, onchange) => {
  const inp = h('input', { type: 'checkbox' }); inp.checked = !!checked;
  inp.addEventListener('change', () => onchange && onchange(inp.checked));
  const el = h('label', { class: 'chk' }, inp, label);
  el.get = () => inp.checked; el.set = v => { inp.checked = !!v; };
  return el;
};
ui.select = (options, value, onchange) => {
  const s = h('select', {}, options.map(o => { const [v, l] = Array.isArray(o) ? o : [o, o]; return h('option', { value: v }, l); }));
  s.value = value; s.addEventListener('change', () => onchange && onchange(s.value));
  return s;
};
ui.num = (value, o = {}, onchange) => {
  const i = h('input', { type: 'number', step: o.step || 1 }); if (o.min != null) i.min = o.min; if (o.max != null) i.max = o.max; i.value = value;
  i.addEventListener('input', () => onchange && onchange(+i.value)); return i;
};
ui.callout = (html, kind = '') => h('div', { class: 'callout ' + kind, html });
ui.stat = (label, value) => { const b = h('b', {}, value); const el = h('div', { class: 'stat' }, b, h('span', {}, label)); el.set = v => { b.textContent = v; }; return el; };
ui.table = (headers, rows) => h('table', {}, h('thead', {}, h('tr', {}, headers.map(x => h('th', {}, x)))), h('tbody', {}, rows.map(r => h('tr', {}, r.map(c => h('td', c && c.nodeType ? {} : { html: String(c) }, c && c.nodeType ? c : null))))));

/* ui.tabs(parent, [{id,label,mount(el)}]) — panels mount lazily on first view */
ui.tabs = (parent, tabs, initial) => {
  const panels = {}; const mounted = {};
  const bar = ui.seg(tabs.map(t => [t.id, t.label]), initial || tabs[0].id, id => show(id));
  parent.append(h('div', { class: 'row' }, bar));
  tabs.forEach(t => { panels[t.id] = h('div', { style: { display: 'none' } }); parent.append(panels[t.id]); });
  function show(id) {
    tabs.forEach(t => { panels[t.id].style.display = t.id === id ? '' : 'none'; });
    if (!mounted[id]) { mounted[id] = true; tabs.find(t => t.id === id).mount(panels[id]); }
  }
  show(initial || tabs[0].id);
  return { show: id => { bar.set(id, true); show(id); } };
};

/* ui.bars(parent, labels, {}) -> update(values, {max, fmt, dim:[bool], colors:[css], hl:index}) ; values default 0..1 shown as % */
ui.bars = (parent, labels, o = {}) => {
  const rows = labels.map(l => { const fill = h('div', { class: 'fill' }); const v = h('span', { class: 'bv' }); return { el: h('div', { class: 'brow' }, h('span', { class: 'bl', title: l }, l), h('div', { class: 'track' }, fill), v), fill, v }; });
  const box = h('div', { class: 'bars' }, rows.map(r => r.el)); parent.append(box);
  const update = (vals, opt = {}) => {
    const max = opt.max != null ? opt.max : 1; const f = opt.fmt || o.fmt || (x => (x * 100).toFixed(1) + '%');
    rows.forEach((r, i) => {
      r.fill.style.width = (M.clamp(vals[i] / max, 0, 1) * 100) + '%'; r.v.textContent = f(vals[i]);
      r.el.classList.toggle('dim', !!(opt.dim && opt.dim[i])); r.el.classList.toggle('hl', opt.hl === i);
      r.fill.style.background = opt.colors && opt.colors[i] ? opt.colors[i] : '';
    });
  };
  update.box = box; return update;
};

/* ---------- canvas ---------- */
/* const c = ui.canvas(parent, height); c.g (2D ctx in CSS pixels), c.w, c.h, c.cv; set c.redraw = fn to repaint on resize */
ui.canvas = (parent, height = 300, o = {}) => {
  const wrap = h('div', { class: 'cvwrap' }); const cv = h('canvas'); wrap.append(cv); parent.append(wrap);
  const api = { cv, wrap, w: 600, h: height, g: null, redraw: null };
  api.fit = () => {
    const w = Math.max(240, Math.floor(wrap.clientWidth || o.width || 600)); const dpr = window.devicePixelRatio || 1;
    cv.width = w * dpr; cv.height = height * dpr; cv.style.width = w + 'px'; cv.style.height = height + 'px';
    api.g = cv.getContext('2d'); if (api.g) api.g.setTransform(dpr, 0, 0, dpr, 0, 0); api.w = w;
  };
  api.fit();
  let t; const onr = () => { clearTimeout(t); t = setTimeout(() => { const w = wrap.clientWidth; if (!w || Math.max(240, Math.floor(w)) === api.w) return; api.fit(); api.redraw && api.redraw(); }, 80); };
  window.addEventListener('resize', onr); LML.onCleanup(() => window.removeEventListener('resize', onr));
  api.pos = e => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  return api;
};
/* ui.drag(canvasEl, () => [[x,y],...], (index,x,y)=>{}, onEnd) — draggable handles in CSS pixels */
ui.drag = (cv, getHandles, onMove, onEnd) => {
  let active = -1; cv.style.touchAction = 'none';
  const pos = e => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  cv.addEventListener('pointerdown', e => {
    const [x, y] = pos(e); let best = -1, bd = 20;
    getHandles().forEach((p, i) => { const d = Math.hypot(p[0] - x, p[1] - y); if (d < bd) { bd = d; best = i; } });
    if (best >= 0) { active = best; try { cv.setPointerCapture(e.pointerId); } catch (_) {} e.preventDefault(); }
  });
  cv.addEventListener('pointermove', e => { if (active >= 0) { const [x, y] = pos(e); onMove(active, x, y); } });
  const end = () => { if (active >= 0) { active = -1; onEnd && onEnd(); } };
  cv.addEventListener('pointerup', end); cv.addEventListener('pointercancel', end);
};
/* ui.plot(g, {x,y,w,h, xmin,xmax,ymin,ymax, series:[{pts:[[x,y]],color,width,dash,fill}], dots:[{x,y,color,r,hollow}], xlabel,ylabel, xticks,yticks, grid})
   Draws axes+data inside the box (x,y,w,h) of the canvas. Returns {X(x),Y(y),iX(px),iY(py)} mapping data<->pixels. */
ui.plot = (g, o) => {
  const T = ui.theme(); const pad = { l: 44, r: 12, t: 12, b: 32 };
  const bx = (o.x || 0) + pad.l, by = (o.y || 0) + pad.t, bw = o.w - pad.l - pad.r, bh = o.h - pad.t - pad.b;
  const X = v => bx + (v - o.xmin) / (o.xmax - o.xmin) * bw, Y = v => by + bh - (v - o.ymin) / (o.ymax - o.ymin) * bh;
  const iX = p => o.xmin + (p - bx) / bw * (o.xmax - o.xmin), iY = p => o.ymin + (by + bh - p) / bh * (o.ymax - o.ymin);
  const nf = v => (Math.abs(v) >= 1000 ? (v / 1000).toFixed(1) + 'k' : (+v.toFixed(2)).toString());
  g.save(); g.font = '11px system-ui,sans-serif'; g.lineWidth = 1;
  const xt = o.xticks || 5, yt = o.yticks || 4;
  g.fillStyle = T.muted; g.strokeStyle = T.border;
  for (let i = 0; i <= xt; i++) { const v = o.xmin + (o.xmax - o.xmin) * i / xt, px = X(v); if (o.grid !== false) { g.beginPath(); g.moveTo(px, by); g.lineTo(px, by + bh); g.stroke(); } g.textAlign = 'center'; g.fillText(nf(v), px, by + bh + 14); }
  for (let i = 0; i <= yt; i++) { const v = o.ymin + (o.ymax - o.ymin) * i / yt, py = Y(v); if (o.grid !== false) { g.beginPath(); g.moveTo(bx, py); g.lineTo(bx + bw, py); g.stroke(); } g.textAlign = 'right'; g.fillText(nf(v), bx - 5, py + 4); }
  if (o.xlabel) { g.textAlign = 'center'; g.fillText(o.xlabel, bx + bw / 2, by + bh + 28); }
  if (o.ylabel) { g.save(); g.translate((o.x || 0) + 11, by + bh / 2); g.rotate(-Math.PI / 2); g.textAlign = 'center'; g.fillText(o.ylabel, 0, 0); g.restore(); }
  g.save(); g.beginPath(); g.rect(bx, by, bw, bh); g.clip();
  (o.series || []).forEach(s => {
    if (!s.pts.length) return;
    g.beginPath(); s.pts.forEach((p, i) => (i ? g.lineTo(X(p[0]), Y(p[1])) : g.moveTo(X(p[0]), Y(p[1]))));
    if (s.fill) { g.lineTo(X(s.pts[s.pts.length - 1][0]), Y(Math.max(o.ymin, 0))); g.lineTo(X(s.pts[0][0]), Y(Math.max(o.ymin, 0))); g.closePath(); g.globalAlpha = .18; g.fillStyle = s.color || T.accent; g.fill(); g.globalAlpha = 1; g.beginPath(); s.pts.forEach((p, i) => (i ? g.lineTo(X(p[0]), Y(p[1])) : g.moveTo(X(p[0]), Y(p[1])))); }
    g.strokeStyle = s.color || T.accent; g.lineWidth = s.width || 2; g.setLineDash(s.dash || []); g.stroke(); g.setLineDash([]);
  });
  (o.dots || []).forEach(d => {
    g.beginPath(); g.arc(X(d.x), Y(d.y), d.r || 4, 0, Math.PI * 2);
    if (d.hollow) { g.strokeStyle = d.color || T.accent; g.lineWidth = 2; g.stroke(); } else { g.fillStyle = d.color || T.accent; g.fill(); }
  });
  g.restore(); g.strokeStyle = T.muted; g.strokeRect(bx, by, bw, bh); g.restore();
  return { X, Y, iX, iY, bx, by, bw, bh };
};
ui.clear = c => { c.g.clearRect(0, 0, c.w, c.h); };
ui.color = (i) => ui.theme().cat[i % 6];

/* ---------- toast / modal ---------- */
LML.toast = msg => { const t = document.getElementById('toast'); t.textContent = msg; t.classList.add('show'); clearTimeout(LML._tt); LML._tt = setTimeout(() => t.classList.remove('show'), 2200); };
function modal(content) {
  const m = document.getElementById('modal'); m.innerHTML = ''; m.classList.remove('hidden');
  const close = () => m.classList.add('hidden');
  m.onclick = e => { if (e.target === m) close(); };
  m.append(h('div', { class: 'box' }, iconBtn(icon('close'), 'Close', close, 'xbtn'), content));
}

/* ---------- optional live LLM (bring your own key; the browser calls the chosen provider directly) ---------- */
const THINK = 1024; // extra output room for models whose reasoning tokens count against the limit
const PROVIDERS = {
  groq: {
    name: 'Groq', host: 'api.groq.com', model: 'openai/gpt-oss-20b', hint: 'gsk_… (optional)',
    request(key, model, system, user, max) {
      const oss = model.includes('gpt-oss');
      return { url: 'https://api.groq.com/openai/v1/chat/completions', headers: { authorization: 'Bearer ' + key },
        body: { model, max_completion_tokens: oss ? max + THINK : max, ...(oss && { reasoning_effort: 'low', include_reasoning: false }), messages: [...(system ? [{ role: 'system', content: system }] : []), { role: 'user', content: user }] } };
    },
    text: j => j.choices?.[0]?.message?.content || '',
  },
  google: {
    name: 'Google AI Studio', host: 'generativelanguage.googleapis.com', model: 'gemini-3.8-flash', hint: 'Google AI Studio key (optional)',
    request(key, model, system, user, max) {
      return { url: 'https://generativelanguage.googleapis.com/v1beta/models/' + encodeURIComponent(model.replace(/^models\//, '')) + ':generateContent', headers: { 'x-goog-api-key': key },
        body: { ...(system && { systemInstruction: { parts: [{ text: system }] } }), contents: [{ role: 'user', parts: [{ text: user }] }], generationConfig: { maxOutputTokens: max + THINK } } };
    },
    text: j => (j.candidates?.[0]?.content?.parts || []).filter(p => !p.thought).map(p => p.text || '').join(''),
  },
  anthropic: {
    name: 'Anthropic', host: 'api.anthropic.com', model: 'claude-haiku-5-5', hint: 'sk-ant-… (optional)',
    request(key, model, system, user, max) {
      return { url: 'https://api.anthropic.com/v1/messages', headers: { 'x-api-key': key, 'anthropic-version': '2023-06-01', 'anthropic-dangerous-direct-browser-access': 'true' },
        body: { model, max_tokens: max, system, messages: [{ role: 'user', content: user }] } };
    },
    text: j => (j.content || []).map(b => b.text || '').join(''),
  },
};
/* Anthropic keeps the original storage names, so a key saved earlier still works */
const slot = (base, p) => p === 'anthropic' ? base : base + '_' + p;
LML.llm = {
  provider: () => { const p = store.get('provider', 'groq'); return PROVIDERS[p] ? p : 'groq'; },
  key(p = this.provider()) { return store.get(slot('apikey', p), ''); },
  model(p = this.provider()) { return store.get(slot('model', p), PROVIDERS[p].model); },
  has() { return !!this.key(); },
  /* LML.llm.ask({system, user, max_tokens}) -> Promise<string>. Rejects with Error if no key / API error. */
  async ask({ system, user, max_tokens = 600 }) {
    const p = PROVIDERS[this.provider()];
    if (!this.has()) throw new Error('No ' + p.name + ' API key set — add one under Settings (optional feature).');
    const req = p.request(this.key(), this.model(), system, user, max_tokens);
    const r = await fetch(req.url, { method: 'POST', headers: { 'content-type': 'application/json', ...req.headers }, body: JSON.stringify(req.body) });
    const j = await r.json().catch(() => ({})); if (!r.ok) throw new Error((j.error && j.error.message) || p.name + ' API error ' + r.status);
    const text = p.text(j); if (!text) throw new Error(p.name + ' returned no text. Try again or choose another model in Settings.');
    return text;
  },
};

/* ---------- code blocks (syntax highlight) ---------- */
const KW = {
  python: 'def|class|return|if|elif|else|for|while|in|import|from|as|with|try|except|finally|raise|lambda|yield|async|await|not|and|or|is|None|True|False|pass|break|continue|global|nonlocal|assert|del|print',
  typescript: 'const|let|var|function|return|if|else|for|while|of|in|import|from|export|default|class|extends|new|async|await|try|catch|finally|throw|interface|type|enum|null|undefined|true|false|this|typeof|as|implements|public|private|readonly|void|static',
  sql: 'select|from|where|group|by|order|limit|join|left|inner|on|insert|into|values|create|table|index|using|extension|if|exists|as|and|or|not|null|primary|key|default|with|update|set|delete|desc|asc|returning|distinct|having|union|all|case|when|then|else|end',
  bash: 'if|then|else|fi|for|do|done|in|while|export|echo|cd|pip|npm|npx|python|node|curl|docker|git|source|cat',
  json: 'true|false|null', yaml: 'true|false|null',
};
KW.javascript = KW.typescript;
const CMT = { python: '#.*$', yaml: '#.*$', bash: '#.*$', typescript: '//.*$', javascript: '//.*$', sql: '--.*$', json: '(?!)' };
const STR_SRC = /"""[\s\S]*?"""|'''[\s\S]*?'''|`[^`]*`|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'/.source;
/* highlight(src, lang) -> array of lines; each line is an array of [cls, text] */
function highlight(src, lang) {
  const kw = new Set((KW[lang] || '').split('|')); const sql = lang === 'sql';
  const re = new RegExp('(' + (CMT[lang] || '#.*$') + ')|(' + STR_SRC + ')|(\\b\\d+(?:\\.\\d+)?\\b)|([A-Za-z_$][\\w$]*)', 'gm');
  const lines = [[]]; let last = 0, m;
  const push = (cls, text) => text.split('\n').forEach((p, i) => { if (i > 0) lines.push([]); if (p) lines[lines.length - 1].push([cls, p]); });
  while ((m = re.exec(src))) {
    if (m.index > last) push('', src.slice(last, m.index));
    let cls = '';
    if (m[1]) cls = 'c'; else if (m[2]) cls = 's'; else if (m[3]) cls = 'n';
    else if (m[4]) { const w = m[4]; if (kw.has(sql ? w.toLowerCase() : w)) cls = 'k'; else if (src[m.index + w.length] === '(') cls = 'f'; else if (/^[A-Z][a-z]/.test(w)) cls = 't'; }
    push(cls, m[0]); last = re.lastIndex;
  }
  if (last < src.length) push('', src.slice(last));
  return lines;
}
LML.highlight = highlight;
function codeLines(pre, lines, onclick) {
  pre.innerHTML = '';
  lines.forEach((ln, i) => {
    const row = h('div', { class: 'cl' + (onclick ? ' pick' : ''), 'data-n': i + 1 }, h('span', { class: 'ln' }, i + 1), h('span', { class: 'lt' }, ln.map(([c, t]) => (c ? h('span', { class: 'tk-' + c }, t) : t))));
    if (onclick) row.addEventListener('click', () => onclick(i + 1, row));
    pre.append(row);
  });
}
/* ui.code({title, file, desc, lang, src: string | {python:'..', typescript:'..'}, explain: [[ '3-5', 'text' ]] | {python:[..]}}) */
ui.code = b => {
  const variants = typeof b.src === 'string' ? { [b.lang || 'python']: b.src } : b.src;
  const langs = Object.keys(variants); const pref = store.get('lang', 'python');
  let cur = langs.includes(pref) ? pref : langs[0];
  const pre = h('pre', { class: 'codepre' }); const exBox = h('div', { class: 'explain' });
  const label = { python: 'Python', typescript: 'TypeScript', javascript: 'JavaScript', sql: 'SQL', bash: 'Shell', json: 'JSON', yaml: 'YAML' };
  const seg = langs.length > 1 ? ui.seg(langs.map(l => [l, label[l] || l]), cur, v => { cur = v; store.set('lang', v); draw(); }) : h('span', { class: 'chip' }, label[cur] || cur);
  const copy = ui.btn('Copy', () => { try { navigator.clipboard.writeText(variants[cur]); LML.toast('Copied'); } catch (e) { LML.toast('Copy failed'); } }, 'sec sm');
  const parseRange = s => { const [a, b2] = String(s).split('-').map(Number); return [a, b2 || a]; };
  function draw() {
    codeLines(pre, highlight(variants[cur], cur)); exBox.innerHTML = '';
    const ex = Array.isArray(b.explain) ? b.explain : (b.explain && b.explain[cur]) || [];
    if (ex.length) exBox.append(h('div', { class: 'small muted', style: { margin: '8px 0 4px' } }, 'Walkthrough — click a step to highlight its lines'), h('ol', { class: 'exlist' }, ex.map(([range, text]) => h('li', { onclick: () => {
      const [a, z] = parseRange(range); const rows = [...pre.children]; const on = rows[a - 1] && rows[a - 1].classList.contains('hl');
      rows.forEach(r => r.classList.remove('hl')); if (!on) { rows.slice(a - 1, z).forEach(r => r.classList.add('hl')); rows[a - 1] && rows[a - 1].scrollIntoView({ block: 'nearest' }); }
    } }, h('code', {}, 'L' + range), ' ', h('span', { html: text })))));
  }
  draw();
  return h('div', { class: 'codeblock' }, b.title ? h('h3', {}, b.title) : null, b.desc ? h('div', { class: 'small', html: b.desc, style: { marginBottom: '8px' } }) : null,
    h('div', { class: 'codehead' }, h('span', { class: 'fname' }, b.file || ''), h('span', { style: { flex: 1 } }), seg, copy), pre, exBox);
};
/* "find the bug" task built from impl.debug = {title, desc, lang, src, bad: lineNumber | [lineNumbers], why, hint} */
function debugTask(d) {
  return { title: d.title || 'Find the bug', desc: (d.desc || 'This code has a bug. Click the line that is wrong.'), hint: d.hint,
    mount(el, { complete }) {
      const bad = [].concat(d.bad); const pre = h('pre', { class: 'codepre' }); const fb = h('div', { class: 'fb' }); let solved = false, tries = 0;
      codeLines(pre, highlight(d.src, d.lang || 'python'), (n, row) => {
        if (solved) return;
        if (bad.includes(n)) { solved = true; row.classList.add('good'); fb.innerHTML = '<span class="good">✓ Found it.</span> ' + (d.why || ''); complete(); }
        else { tries++; row.classList.add('wrong'); fb.innerHTML = '<span class="bad">Line ' + n + ' is fine.</span> Look again' + (tries >= 3 && d.hint ? ' (see the hint button).' : '.'); }
      });
      el.append(h('div', { class: 'codeblock' }, pre), fb);
    } };
}

/* ---------- diagrams (inline SVG; follows light/dark theme via CSS vars) ---------- */
const SVGNS = 'http://www.w3.org/2000/svg'; let dgId = 0;
function sv(tag, attrs, ...kids) {
  const e = document.createElementNS(SVGNS, tag);
  if (attrs) for (const [k, v] of Object.entries(attrs)) { if (v == null || v === false) continue; if (k === 'style' && typeof v === 'object') Object.assign(e.style, v); else e.setAttribute(k, v); }
  kids.flat().forEach(c => { if (c != null) e.append(c.nodeType ? c : document.createTextNode(String(c))); });
  return e;
}
const KIND = { user: '--accent2', service: '--accent', model: '--c4', store: '--c6', external: '--muted', worker: '--c3', queue: '--c5' };
function arrowMarker(id) { return sv('defs', null, sv('marker', { id, viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: 'auto-start-reverse' }, sv('path', { d: 'M0,0 L10,5 L0,10 z', style: { fill: 'var(--muted)' } }))); }
const haloStyle = { paintOrder: 'stroke', stroke: 'var(--panel)', strokeWidth: '5px', strokeLinejoin: 'round' };
const clip = (s, n) => (String(s).length > n ? String(s).slice(0, n - 1) + '…' : String(s));
/* flow: {cols:[[{id,label,sub,kind}]], edges:[[from,to,label,'dashed'?]], groups:[{label,ids:[]}]} */
function flowSvg(spec) {
  const NW = 146, NH = 52, CG = 74, RG = 18, P = 14; const mid = 'ar' + (++dgId); const cols = spec.cols; const pos = {};
  const maxRows = Math.max(...cols.map(c => c.length)); const maxH = maxRows * NH + (maxRows - 1) * RG;
  const GT = spec.groups && spec.groups.length ? 14 : 0; // headroom so group boxes and labels are not clipped
  cols.forEach((col, ci) => { const colH = col.length * NH + (col.length - 1) * RG; col.forEach((n, ri) => { pos[n.id] = { n, ci, x: P + ci * (NW + CG), y: P + GT + (maxH - colH) / 2 + ri * (NH + RG) }; }); });
  const back = (spec.edges || []).filter(e => pos[e[0]] && pos[e[1]] && pos[e[1]].ci < pos[e[0]].ci).length;
  const W = P * 2 + cols.length * NW + (cols.length - 1) * CG, H = P * 2 + maxH + (back ? 50 : 0) + (spec.groups ? 14 : 0);
  const svg = sv('svg', { viewBox: `0 0 ${W} ${H}`, width: W, height: H, style: { width: '100%', minWidth: Math.min(W, 700) + 'px', height: 'auto', font: '12px system-ui,sans-serif' } }, arrowMarker(mid));
  (spec.groups || []).forEach(g => {
    const ps = g.ids.map(i => pos[i]).filter(Boolean); if (!ps.length) return;
    const x0 = Math.min(...ps.map(p => p.x)) - 9, y0 = Math.min(...ps.map(p => p.y)) - 20, x1 = Math.max(...ps.map(p => p.x)) + NW + 9, y1 = Math.max(...ps.map(p => p.y)) + NH + 9;
    svg.append(sv('rect', { x: x0, y: y0, width: x1 - x0, height: y1 - y0, rx: 10, style: { fill: 'none', stroke: 'var(--muted)', strokeDasharray: '5 4' } }), sv('text', { x: x0 + 8, y: y0 + 13, style: { fill: 'var(--muted)', fontSize: '11px', fontWeight: 600 } }, g.label));
  });
  let bi = 0; const labels = [];
  (spec.edges || []).forEach(([a, b, label, opt]) => {
    const s = pos[a], d = pos[b]; if (!s || !d) return; let p0, p1, p2, p3;
    if (d.ci > s.ci) { p0 = [s.x + NW, s.y + NH / 2]; p3 = [d.x, d.y + NH / 2]; const dx = (p3[0] - p0[0]) / 2; p1 = [p0[0] + dx, p0[1]]; p2 = [p3[0] - dx, p3[1]]; }
    else if (d.ci === s.ci) { const down = d.y > s.y; p0 = [s.x + NW / 2, down ? s.y + NH : s.y]; p3 = [d.x + NW / 2, down ? d.y : d.y + NH]; p1 = [p0[0], (p0[1] + p3[1]) / 2]; p2 = [p3[0], (p0[1] + p3[1]) / 2]; }
    else { const yb = Math.max(s.y, d.y) + NH + 34 + bi++ * 8; p0 = [s.x + NW / 2, s.y + NH]; p3 = [d.x + NW / 2, d.y + NH]; p1 = [p0[0], yb]; p2 = [p3[0], yb]; }
    svg.append(sv('path', { class: 'edge', d: `M${p0} C${p1} ${p2} ${p3}`, fill: 'none', 'marker-end': `url(#${mid})`, style: { stroke: 'var(--muted)', strokeWidth: '1.6px', strokeDasharray: opt === 'dashed' ? '5 4' : '' } }));
    if (label) { const t = .5, k = (1 - t); const x = k ** 3 * p0[0] + 3 * k * k * t * p1[0] + 3 * k * t * t * p2[0] + t ** 3 * p3[0], y = k ** 3 * p0[1] + 3 * k * k * t * p1[1] + 3 * k * t * t * p2[1] + t ** 3 * p3[1]; labels.push(sv('text', { x, y: y - 4, 'text-anchor': 'middle', style: Object.assign({ fill: 'var(--text)', fontSize: '10.5px' }, haloStyle) }, clip(label, 26))); }
  });
  Object.values(pos).forEach(({ n, x, y }) => {
    const col = `var(${KIND[n.kind] || '--accent'})`;
    svg.append(sv('rect', { x, y, width: NW, height: NH, rx: 9, style: { fill: 'var(--panel2)', stroke: col, strokeWidth: '1.6px' } }), sv('rect', { x, y: y + 6, width: 4, height: NH - 12, rx: 2, style: { fill: col } }),
      sv('text', { x: x + NW / 2 + 2, y: y + (n.sub ? 21 : 31), 'text-anchor': 'middle', style: { fill: 'var(--text)', fontWeight: 700, fontSize: '12.5px' } }, clip(n.label, 21)),
      n.sub ? sv('text', { x: x + NW / 2 + 2, y: y + 37, 'text-anchor': 'middle', style: { fill: 'var(--muted)', fontSize: '10.5px' } }, clip(n.sub, 26)) : null);
  });
  labels.forEach(l => svg.append(l));
  return svg;
}
/* seq: {actors:['User','App'], msgs:[[from,to,label,'dashed'|'note'?]]} — messages are auto-numbered */
function seqSvg(spec) {
  const A = spec.actors, CW = Math.max(150, Math.min(210, 900 / A.length)), P = 12, TOP = 44, STEP = 42; const mid = 'ar' + (++dgId);
  const W = A.length * CW + P * 2, H = TOP + spec.msgs.length * STEP + 24; const X = a => P + A.indexOf(a) * CW + CW / 2;
  const svg = sv('svg', { viewBox: `0 0 ${W} ${H}`, width: W, height: H, style: { width: '100%', minWidth: Math.min(W, 700) + 'px', height: 'auto', font: '12px system-ui,sans-serif' } }, arrowMarker(mid));
  A.forEach(a => svg.append(sv('line', { x1: X(a), y1: 34, x2: X(a), y2: H - 8, style: { stroke: 'var(--border)', strokeDasharray: '4 4', strokeWidth: '1.5px' } }), sv('rect', { x: X(a) - 62, y: 6, width: 124, height: 28, rx: 8, style: { fill: 'var(--panel2)', stroke: 'var(--accent)', strokeWidth: '1.5px' } }), sv('text', { x: X(a), y: 24, 'text-anchor': 'middle', style: { fill: 'var(--text)', fontWeight: 700 } }, clip(a, 18))));
  let n = 0;
  spec.msgs.forEach(([from, to, label, opt], i) => {
    const y = TOP + i * STEP + 18; const g = sv('g', { class: 'msg' }); svg.append(g);
    if (opt === 'note') { const x0 = Math.min(X(from), X(to)) - 70, x1 = Math.max(X(from), X(to)) + 70; g.append(sv('rect', { x: x0, y: y - 16, width: x1 - x0, height: 26, rx: 6, style: { fill: 'color-mix(in srgb,var(--warn) 14%,var(--panel))', stroke: 'var(--warn)' } }), sv('text', { x: (x0 + x1) / 2, y: y + 1, 'text-anchor': 'middle', style: { fill: 'var(--text)', fontSize: '11px' } }, clip(label, Math.floor((x1 - x0) / 6.2)))); return; }
    n++; const txt = n + '. ' + label;
    if (from === to) { const x = X(from); g.append(sv('path', { d: `M${x},${y - 10} h34 v18 h-34`, fill: 'none', 'marker-end': `url(#${mid})`, style: { stroke: 'var(--muted)', strokeWidth: '1.6px' } }), sv('text', { x: x + 40, y: y + 3, style: Object.assign({ fill: 'var(--text)', fontSize: '11px' }, haloStyle) }, clip(txt, 34))); return; }
    g.append(sv('line', { x1: X(from), y1: y, x2: X(to), y2: y, 'marker-end': `url(#${mid})`, style: { stroke: 'var(--muted)', strokeWidth: '1.6px', strokeDasharray: opt === 'dashed' ? '5 4' : '' } }), sv('text', { x: (X(from) + X(to)) / 2, y: y - 6, 'text-anchor': 'middle', style: Object.assign({ fill: 'var(--text)', fontSize: '11px' }, haloStyle) }, clip(txt, Math.floor(Math.abs(X(to) - X(from)) / 5.6))));
  });
  return svg;
}
/* ui.diagram({type:'flow'|'seq', title, caption, ...}) */
ui.diagram = spec => {
  const seq = spec.type === 'seq'; const svg = seq ? seqSvg(spec) : flowSvg(spec); let timers = [];
  const idle = seq ? '▶ Play step by step' : '▶ Animate data flow';
  const btn = ui.btn(idle, () => {
    if (!seq) { btn.textContent = svg.classList.toggle('flowing') ? '⏸ Stop' : idle; return; }
    timers.forEach(clearTimeout); const msgs = [...svg.querySelectorAll('.msg')]; msgs.forEach(m => (m.style.opacity = '.07'));
    timers = msgs.map((m, i) => setTimeout(() => (m.style.opacity = '1'), 300 + i * 950));
  }, 'sec sm');
  LML.onCleanup(() => timers.forEach(clearTimeout));
  return h('figure', { class: 'diagram' }, h('div', { class: 'dghead' }, h('h3', {}, spec.title || ''), btn), h('div', { class: 'dgwrap' }, svg), spec.caption ? h('figcaption', { class: 'small muted', html: spec.caption }) : null);
};

/* ---------- implementation content (architecture, code, pitfalls) ---------- */
LML.impls = {};
/* LML.addImpl(lessonId, {deep, diagrams:[...], steps:[...], code:[...], pitfalls:[[title,html]], prod:[html], debug:{...}}) */
LML.addImpl = (id, o) => { LML.impls[id] = o; };
LML.attachImpls = () => {
  LML.flat.forEach(l => { if (l._impl) return; l._impl = true; if (LML.simple && LML.simple[l.id]) l.simple = LML.simple[l.id]; const im = LML.impls[l.id]; if (!im) return; l.impl = im; if (im.debug) l.tasks = (l.tasks || []).concat([debugTask(im.debug)]); });
};
/* LML.buildImpl(l) -> [{key, icon, title, el}] for the implementation-related sections; used by the lesson page and tests */
LML.buildImpl = (l, where, only) => {
  const im = l.impl || {}; const out = [];
  if (where === 'before' ) {
    if (im.deep) out.push({ key: 'deep', icon: '🔬', title: 'Under the hood', el: h('div', { html: im.deep }) });
    if (im.diagrams && im.diagrams.length) { const d = h('div'); chipTabs(d, im.diagrams.map((x, i) => ({ label: x.title || 'Diagram ' + (i + 1), build: c => c.append(ui.diagram(x)) }))); out.push({ key: 'arch', icon: '🏗️', title: 'Architecture', el: d }); }
  } else {
    if ((im.code && im.code.length) || (im.steps && im.steps.length)) out.push({ key: 'build', icon: '💻', title: 'Build it in code', el: h('div', {}, im.steps && im.steps.length ? h('div', { class: 'card', style: { marginBottom: '14px' } }, h('h3', {}, 'Implementation plan'), h('ol', { class: 'steps' }, im.steps.map(s => h('li', { html: s })))) : null, (() => { const d = h('div'); chipTabs(d, (im.code || []).map((c, i) => ({ label: (i + 1) + '. ' + (c.file || c.title || 'code'), build: el => el.append(ui.code(c)) }))); return d; })()) });
    if ((im.pitfalls && im.pitfalls.length) || (im.prod && im.prod.length)) out.push({ key: 'prod', icon: '⚠️', title: 'Pitfalls & production notes', el: h('div', {},
      im.pitfalls && im.pitfalls.length ? h('div', { class: 'usegrid' }, im.pitfalls.map(p => h('div', { class: 'card pit' }, h('h3', {}, p[0]), h('div', { class: 'small', html: p[1] })))) : null,
      im.prod && im.prod.length ? h('div', { class: 'card', style: { marginTop: '14px' } }, h('h3', {}, 'Production checklist'), im.prod.map(t => h('label', { class: 'chk', style: { display: 'flex', margin: '6px 0', alignItems: 'flex-start' } }, h('input', { type: 'checkbox' }), h('span', { html: t })))) : null) });
  }
  return only ? out.filter(x => x.key === only) : out;
};

/* ---------- registration ---------- */
/* LML.addModule({id, num, icon, title, blurb, lessons:[lesson,...]}) ; see js/m1-foundations.js for the lesson shape */
LML.addModule = m => {
  LML.modules.push(m); LML.modules.sort((a, b) => a.num - b.num); LML.byId[m.id] = m;
  m.lessons.forEach((l, i) => { l.module = m; l.idx = i; l.num = m.num + '.' + (i + 1); });
};
LML.addPage = (id, fn) => { LML.pages[id] = fn; };
LML.rebuild = () => rebuildFlat();
function rebuildFlat() { LML.flat = []; LML.modules.forEach(m => m.lessons.forEach(l => { LML.flat.push(l); LML.byId[l.id] = l; })); }

/* ---------- progress ---------- */
let progress = {};
/* saved progress is keyed by lesson id; ignore a damaged value instead of failing to start */
const loadProgress = () => { const p = store.get('progress', {}); return p && typeof p === 'object' && !Array.isArray(p) ? p : {}; };
const hasProgress = m => m.lessons.some(l => progress[l.id]);
/* LML.resetModule(moduleId) forgets the saved progress of one module; every other module keeps its own */
LML.resetModule = id => {
  const m = LML.modules.find(x => x.id === id); if (!m) return;
  m.lessons.forEach(l => { delete progress[l.id]; });
  store.set('progress', progress);
  const v = lastVisit(); if (v && v.lesson.module === m) store.del('last');
};
/* asks first; returns true if the module was reset */
function askResetModule(m) {
  if (!confirm('Reset your progress in "' + m.title + '"?\n\nIts tasks, quizzes and quick checks will be marked as not done. Other modules are not affected.')) return false;
  LML.resetModule(m.id);
  const y = window.scrollY; reload(); window.scrollTo(0, y);
  LML.toast('Progress reset: ' + m.title); return true;
}
const lessonTotals = l => ({ tasks: (l.tasks || []).length, quiz: l.quiz && l.quiz.length ? 1 : 0 });
LML.mode = () => store.get('mode', 'full');
LML.setMode = m => { store.set('mode', m); if (location.hash.startsWith('#/lesson/')) history.replaceState(null, '', location.hash.split('/').slice(0, 3).join('/')); reload(); };
function lessonState(l) {
  if (LML.mode() === 'simple' && l.simple) { const ok = !!(progress[l.id] && progress[l.id].s) || fullState(l).complete; return { done: ok ? 1 : 0, total: 1, complete: ok }; }
  return fullState(l);
}
function fullState(l) {
  const p = progress[l.id] || {}; const t = lessonTotals(l);
  const doneTasks = (p.t || []).filter(Boolean).length; const q = p.q ? 1 : 0;
  const total = t.tasks + t.quiz, done = Math.min(doneTasks, t.tasks) + (t.quiz ? q : 0);
  return { done, total, complete: total > 0 && done === total };
}
function mark(l, kind, i) {
  const p = (progress[l.id] = progress[l.id] || { t: [], q: false });
  const was = lessonState(l).complete;
  if (kind === 'task') (p.t = p.t || [])[i] = true; else if (kind === 'simple') p.s = true; else p.q = true;
  store.set('progress', progress);
  if (!was && lessonState(l).complete) { LML.toast('Lesson complete: ' + l.title); LML.celebrate && LML.celebrate(); }
  renderSide(); updateLessonStatus && updateLessonStatus();
}
let updateLessonStatus = null;

/* ---------- reusable task components ---------- */
const Task = (LML.Task = {});
/* Task.quiz(el, [{q, o:[...], a:index, why}], onPass) */
Task.quiz = (el, items, onPass) => {
  let remaining = items.length;
  items.forEach((it, qi) => {
    const fb = h('div', { class: 'fb' }); let solved = false;
    const btns = it.o.map((txt, oi) => h('button', { class: 'qopt', type: 'button', onclick: () => {
      if (solved) return;
      if (oi === it.a) { solved = true; btns[oi].classList.add('ok'); fb.innerHTML = '<span class="good">✓ Correct.</span> ' + (it.why || ''); btns.forEach(b => (b.disabled = true)); if (--remaining === 0 && onPass) onPass(); }
      else { btns[oi].classList.add('no'); btns[oi].disabled = true; fb.innerHTML = '<span class="bad">Not quite — try another option.</span>'; }
    }, html: txt }));
    el.append(h('div', { class: 'qq' }, h('div', { class: 'qt', html: (qi + 1) + '. ' + it.q }), btns, fb));
  });
};
/* Task.numeric(el, {q, answer, tol (absolute) | tolRel (fraction), unit, why, hint}, complete) */
Task.numeric = (el, o, complete) => {
  const inp = h('input', { type: 'text', placeholder: 'your answer' }); const fb = h('div', { class: 'fb' }); let tries = 0;
  const check = () => {
    const v = parseFloat(String(inp.value).replace(/[$,\s]/g, '')); if (!Number.isFinite(v)) { fb.innerHTML = '<span class="bad">Enter a number.</span>'; return; }
    const tol = o.tol != null ? o.tol : Math.abs(o.answer) * (o.tolRel != null ? o.tolRel : 0.02);
    if (Math.abs(v - o.answer) <= tol) { fb.innerHTML = '<span class="good">✓ Correct!</span> ' + (o.why || ''); complete(); }
    else { tries++; fb.innerHTML = '<span class="bad">Not quite.</span> ' + (tries >= 2 && o.hint ? 'Hint: ' + o.hint : 'Check your arithmetic and try again.'); }
  };
  inp.addEventListener('keydown', e => { if (e.key === 'Enter') check(); });
  el.append(h('div', { html: o.q }), h('div', { class: 'row' }, inp, o.unit ? h('span', { class: 'muted' }, o.unit) : null, ui.btn('Check', check)), fb);
};
/* Task.classify(el, {items:[[text, catIndex, why?]], cats:['A','B']}, complete) — pick a category for every item */
Task.classify = (el, o, complete) => {
  let correct = 0; const solved = new Set();
  o.items.forEach(([text, ans, why], i) => {
    const fb = h('span', { class: 'fb small' });
    const btns = o.cats.map((c, ci) => h('button', { class: 'btn sec sm', type: 'button', onclick: () => {
      if (solved.has(i)) return;
      if (ci === ans) { solved.add(i); btns[ci].classList.remove('sec'); btns[ci].classList.add('good'); fb.innerHTML = '✓ ' + (why || ''); if (++correct === o.items.length) complete(); }
      else { fb.innerHTML = '<span class="bad">✗ Not that one.</span> ' + (why ? '' : ''); }
    } }, c));
    el.append(h('div', { class: 'crow' }, h('div', { class: 'ct', html: text }), h('div', {}, btns), fb));
  });
};
/* Task.multi(el, {q, options:[...], correct:[indexes], why}, complete) — checkbox list */
Task.multi = (el, o, complete) => {
  const boxes = o.options.map(t => { const i = h('input', { type: 'checkbox' }); return { i, l: h('label', { class: 'chk', style: { display: 'flex', margin: '4px 0' } }, i, h('span', { html: t })) }; });
  const fb = h('div', { class: 'fb' });
  const check = () => {
    const sel = boxes.map((b, i) => (b.i.checked ? i : -1)).filter(i => i >= 0);
    const ok = sel.length === o.correct.length && sel.every(i => o.correct.includes(i));
    if (ok) { fb.innerHTML = '<span class="good">✓ Correct!</span> ' + (o.why || ''); complete(); }
    else { const missed = o.correct.filter(i => !sel.includes(i)).length, wrong = sel.filter(i => !o.correct.includes(i)).length; fb.innerHTML = `<span class="bad">Not yet</span> — ${wrong} selected incorrectly, ${missed} missed.`; }
  };
  el.append(h('div', { html: o.q }), ...boxes.map(b => b.l), h('div', { class: 'row' }, ui.btn('Check', check)), fb);
};
/* Task.order(el, {items:[... in correct order], why}, complete) — rearrange with arrows */
Task.order = (el, o, complete) => {
  const n = o.items.length; const r = M.rng(7); let idx = M.shuffle([...Array(n).keys()], r);
  if (idx.every((v, i) => v === i)) idx.reverse();
  const list = h('div'); const fb = h('div', { class: 'fb' });
  const draw = () => {
    list.innerHTML = '';
    idx.forEach((k, pos) => list.append(h('div', { class: 'crow' },
      h('span', { class: 'chip' }, pos + 1), h('div', { class: 'ct', html: o.items[k] }),
      ui.btn('↑', () => { if (pos > 0) { [idx[pos - 1], idx[pos]] = [idx[pos], idx[pos - 1]]; draw(); } }, 'sec sm'),
      ui.btn('↓', () => { if (pos < n - 1) { [idx[pos + 1], idx[pos]] = [idx[pos], idx[pos + 1]]; draw(); } }, 'sec sm'))));
  };
  draw();
  el.append(list, h('div', { class: 'row' }, ui.btn('Check order', () => {
    const right = idx.filter((k, p) => k === p).length;
    if (right === n) { fb.innerHTML = '<span class="good">✓ Correct order!</span> ' + (o.why || ''); complete(); } else fb.innerHTML = `<span class="bad">${right}/${n} in the right place.</span> Keep going.`;
  })), fb);
};

/* ---------- views ---------- */
function section(key, icon, title, ...kids) { return h('section', { class: 'lsec', id: 'sec-' + key }, h('h2', {}, h('span', { class: 'ic' }, icon), title), ...kids); }

/* ---------- one-at-a-time tabs (appends to parent first so canvases can measure width) ---------- */
function chipTabs(parent, items) {
  const bar = h('div', { class: 'ftabs' }); const body = h('div'); const els = [];
  const btns = items.map((it, i) => h('button', { type: 'button', class: 'ftab', onclick: () => show(i) }, it.label));
  btns.forEach(b => bar.append(b)); parent.append(items.length > 1 ? bar : '', body);
  function show(i) {
    btns.forEach((b, k) => b.classList.toggle('on', k === i)); els.forEach((e, k) => { if (e) e.style.display = k === i ? '' : 'none'; });
    if (!els[i]) { els[i] = h('div'); body.append(els[i]); items[i].build(els[i], btns[i]); } else window.dispatchEvent(new Event('resize'));
  }
  if (items.length) show(0);
  return { show, btns };
}

/* ---------- lessons are split into pages ---------- */
function taskItems(l) {
  const items = (l.tasks || []).map((t, i) => ({ label: 'Task ' + (i + 1), done: () => !!(progress[l.id] && progress[l.id].t && progress[l.id].t[i]), build(el, btn) {
    const badge = h('span', { class: 'badge' }, 'To do'); const card = h('div', { class: 'task' }); const body = h('div');
    const paint = () => { card.classList.add('done'); badge.textContent = '✓ Done'; btn.classList.add('ok'); };
    const done = () => { if (card.classList.contains('done')) return; paint(); mark(l, 'task', i); };
    card.append(h('div', { class: 'thead' }, h('h3', {}, 'Task ' + (i + 1) + ': ' + t.title), badge), h('div', { class: 'small', html: t.desc || '' }), body);
    if (t.hint) { const hb = h('div', { class: 'hintbox' }); card.append(h('div', { class: 'row' }, ui.btn('Hint', () => { hb.innerHTML = hb.innerHTML ? '' : '<div class="callout">' + t.hint + '</div>'; }, 'sec sm')), hb); }
    el.append(card); if (progress[l.id] && progress[l.id].t && progress[l.id].t[i]) paint();
    try { t.mount(body, { complete: done }); } catch (e) { console.error(e); body.append(ui.callout('Task error: ' + esc(e.message), 'bad')); }
  } }));
  if (l.quiz && l.quiz.length) items.push({ label: 'Quiz', done: () => !!(progress[l.id] && progress[l.id].q), build(el, btn) {
    const qb = h('div'); const card = h('div', { class: 'task' }); const badge = h('span', { class: 'badge' }, 'To do');
    const paint = () => { card.classList.add('done'); badge.textContent = '✓ Done'; btn.classList.add('ok'); };
    card.append(h('div', { class: 'thead' }, h('h3', {}, 'Knowledge check'), badge), qb); el.append(card);
    if (progress[l.id] && progress[l.id].q) paint();
    Task.quiz(qb, l.quiz, () => { paint(); mark(l, 'quiz'); });
  } });
  return items;
}
const useGrid = l => h('div', { class: 'usegrid' }, l.uses.map(u => h('div', { class: 'card' }, h('h3', {}, u[0]), h('div', { class: 'small muted', html: u[1] }))));
function lessonPages(l) {
  const simple = LML.mode() === 'simple' && !!l.simple; const P = [];
  const page = (key, label, render) => P.push({ key, label, render });
  const sec = (el, key, icon, title, ...kids) => { const s = section(key, icon, title, ...kids); el.append(s); return s; };
  const playPage = () => page('play', simple ? 'Try it' : 'Playground', el => {
    const box = h('div', { class: 'pg' }, h('div', { class: 'pgtitle' }, simple ? 'Play with it' : l.play.title || 'Playground'), simple ? h('div', { class: 'callout', html: l.simple.try }) : h('div', { class: 'small muted', html: l.play.desc || '' }));
    const body = h('div'); box.append(body); sec(el, 'play', '🧪', simple ? 'Try it yourself' : 'Playground', box);
    try { l.play.mount(body); } catch (e) { console.error(e); body.append(ui.callout('Playground error: ' + esc(e.message), 'bad')); }
  });
  const storyPage = label => page('story', label, el => { sec(el, 'plain', '💡', 'In plain English', LML.plainStory(l)); if (!simple && l.simple.words) sec(el, 'words', '🗣️', 'Words you\'ll hear', LML.plainWords(l)); });
  if (l.simple && simple) storyPage('Story');
  if (simple) {
    if (l.simple.words) page('words', 'Words', el => sec(el, 'words', '🗣️', 'Words you\'ll hear', h('p', { class: 'muted' }, 'Tap a card to see what the word means.'), LML.plainWords(l)));
    if (l.play) playPage();
    page('check', 'Quick check', el => {
      sec(el, 'check', '✅', 'Quick check', LML.buildCheck(l, () => mark(l, 'simple')));
      sec(el, 'more', '🚀', 'Ready for more?', h('div', { class: 'card' }, h('p', {}, 'The technical version adds the full explanation, architecture diagrams, real code and hands-on challenges.'), ui.btn('Show me the technical lesson', () => LML.setMode('full'))));
    });
    return P;
  }
  page('concept', 'Concept', el => { sec(el, 'concept', '📖', 'The concept', h('div', { html: l.learn })); if (l.uses && l.uses.length) sec(el, 'uses', '🧭', 'Where you\'ll see it', useGrid(l)); });
  if (l.simple) storyPage('Plain English');
  if (l.example) page('example', 'Example', el => sec(el, 'example', '🔍', 'Worked example', h('div', { html: l.example })));
  const im = l.impl || {};
  const implPage = (key, label, where) => page(key, label, el => LML.buildImpl(l, where, key).forEach(s => sec(el, s.key, s.icon, s.title, s.el)));
  if (im.deep) implPage('deep', 'Deep dive', 'before');
  if (im.diagrams && im.diagrams.length) implPage('arch', 'Architecture', 'before');
  if (l.play) playPage();
  if ((im.code && im.code.length) || (im.steps && im.steps.length)) implPage('build', 'Code', 'after');
  if ((im.pitfalls && im.pitfalls.length) || (im.prod && im.prod.length)) implPage('prod', 'Production', 'after');
  page('tasks', 'Tasks', el => { const s = sec(el, 'tasks', '🎯', 'Your tasks'); const t = chipTabs(s, taskItems(l)); t.btns.forEach((b, i) => { const it = taskItems(l)[i]; if (it.done()) b.classList.add('ok'); }); });
  if (l.recap && l.recap.length) page('recap', 'Recap', el => sec(el, 'recap', '📝', 'Recap', h('ul', { class: 'recap' }, l.recap.map(r => h('li', { html: r })))));
  return P;
}
LML.lessonPages = l => lessonPages(l).map(p => p.key);

let session = null;
function renderLesson(l, pageKey) {
  const view = document.getElementById('view');
  if (!session || session.id !== l.id) {
    view.innerHTML = '';
    const simple = LML.mode() === 'simple' && !!l.simple;
    const status = h('span', { class: 'tag' });
    updateLessonStatus = () => { const s = lessonState(l); status.textContent = s.complete ? (simple ? '✓ Understood' : '✓ Completed') : simple ? 'Finish the quick check' : `${s.done}/${s.total} tasks done`; };
    updateLessonStatus();
    const pages = lessonPages(l); const stepper = h('nav', { class: 'stepper', 'aria-label': 'Lesson pages' }); const bar = h('i');
    const steps = pages.map((p, i) => h('a', { class: 'step', href: '#/lesson/' + l.id + '/' + p.key }, p.label));
    steps.forEach(s => stepper.append(s));
    const box = h('div'); const nav = h('div', { class: 'navpair' });
    view.append(h('div', { class: 'lhead' },
      h('div', { class: 'crumb' }, h('a', { href: '#/' }, 'Home'), ' › ', l.module.title, ' › Lesson ' + l.num),
      h('h1', {}, l.title), simple ? null : h('div', { class: 'tagline' }, l.tagline),
      h('div', { class: 'row' }, status, h('span', { class: 'muted small' }, '⏱ ' + (simple ? '5 min' : l.time || '20 min')), l.simple ? modeSwitch() : null)),
      h('div', { class: 'toc' }, stepper, h('div', { class: 'pbar' }, bar)), box, nav);
    session = { id: l.id, pages, els: {}, steps, bar, box, nav, i: 0, seen: new Set() };
  }
  const s = session; let i = s.pages.findIndex(p => p.key === pageKey); if (i < 0) i = 0; s.i = i; const key = s.pages[i].key;
  Object.entries(s.els).forEach(([k, el]) => { el.style.display = k === key ? '' : 'none'; });
  if (!s.els[key]) { const el = (s.els[key] = h('div', { class: 'lpage' })); s.box.append(el); s.pages[i].render(el); }
  else { s.els[key].style.display = ''; window.dispatchEvent(new Event('resize')); }
  s.seen.add(key);
  s.steps.forEach((a, k) => { a.classList.toggle('on', k === i); a.classList.toggle('seen', k !== i && s.seen.has(s.pages[k].key)); });
  s.bar.style.width = ((i + 1) / s.pages.length * 100) + '%';
  if (s.steps[i].scrollIntoView) { const st = s.steps[i].parentNode; st.scrollLeft = s.steps[i].offsetLeft - st.clientWidth / 2; }
  const idx = LML.flat.indexOf(l); const prevL = LML.flat[idx - 1], nextL = LML.flat[idx + 1];
  const prevP = s.pages[i - 1], nextP = s.pages[i + 1];
  const prevHref = prevP ? '#/lesson/' + l.id + '/' + prevP.key : prevL ? '#/lesson/' + prevL.id : null;
  const nextHref = nextP ? '#/lesson/' + l.id + '/' + nextP.key : nextL ? '#/lesson/' + nextL.id : '#/roadmap';
  s.prevHref = prevHref; s.nextHref = nextHref;
  s.nav.innerHTML = '';
  s.nav.append(prevHref ? h('a', { href: prevHref }, h('small', {}, prevP ? '← Back' : '← Previous lesson'), prevP ? prevP.label : prevL.title) : h('span', { style: { flex: 1 } }),
    h('a', { class: 'nx primary', href: nextHref }, h('small', {}, nextP ? 'Page ' + (i + 2) + ' of ' + s.pages.length + ' →' : nextL ? 'Next lesson →' : 'Finished!'), nextP ? nextP.label : nextL ? nextL.title : 'See your roadmap'));
}

function modeSwitch() { return ui.seg([['full', 'Technical'], ['simple', 'Plain English']], LML.mode(), LML.setMode); }
function firstIncomplete() { return LML.flat.find(l => !lessonState(l).complete) || LML.flat[0]; }
function lastVisit() {
  const v = store.get('last', null); const m = v && v.match(/^#\/lesson\/([^\/]+)/);
  return m && LML.byId[m[1]] && LML.byId[m[1]].learn ? { href: v, lesson: LML.byId[m[1]] } : null;
}
const doneIn = m => m.lessons.filter(l => lessonState(l).complete).length;
function lessonLink(l, cur) {
  const s = lessonState(l);
  return h('a', { class: 'navlink' + (cur === l.id ? ' active' : '') + (s.complete ? ' done' : s.done ? ' part' : ''), href: '#/lesson/' + l.id, onclick: closeDrawer }, h('span', { class: 'dot' }, s.complete ? '✓' : ''), l.title);
}

/* ---------- home: deliberately simple ---------- */
function renderHome() {
  const view = document.getElementById('view');
  const wasOpen = new Set([...view.querySelectorAll('details[data-mod][open]')].map(d => d.dataset.mod)); // keep dropdowns open when redrawing
  view.innerHTML = '';
  const total = LML.flat.length, done = LML.flat.filter(l => lessonState(l).complete).length;
  const last = lastVisit(); const next = last || { href: '#/lesson/' + firstIncomplete().id, lesson: firstIncomplete() };
  view.append(h('div', { class: 'hero' },
    h('h1', {}, 'Learn AI, one step at a time'),
    h('p', {}, 'Short lessons with pictures, hands-on playgrounds and tasks. Start with the basics or jump to any topic.'),
    h('div', { class: 'row' }, h('a', { class: 'btn', href: next.href }, last ? 'Continue: ' + next.lesson.title + ' →' : 'Start learning →'), h('a', { class: 'btn ghost', href: '#/roadmap' }, 'Roadmap'))));
  view.append(h('div', { class: 'homebar' },
    h('div', { class: 'homeprog' }, h('div', { class: 'small muted' }, done + ' of ' + total + ' lessons done'), h('div', { class: 'pbar' }, h('i', { style: { width: (total ? done / total * 100 : 0) + '%' } }))),
    modeSwitch()));
  if (LML.homeStory) {
    const body = h('div'); const d = h('details', { class: 'acc' }, h('summary', {}, h('span', { class: 'acc-title' }, 'Watch: what happens when you ask an AI a question?')), body);
    d.addEventListener('toggle', () => { if (d.open && !body.firstChild) body.append(LML.homeStory()); });
    view.append(d);
  }
  view.append(h('h2', { class: 'homeh' }, 'Modules'));
  LML.modules.forEach(m => {
    const d = doneIn(m);
    view.append(h('details', { class: 'acc', 'data-mod': m.id, open: wasOpen.has(m.id) },
      h('summary', {}, h('span', { class: 'acc-num' }, modNum(m)), h('span', { class: 'acc-title' }, m.title), h('span', { class: 'mini' }, h('i', { style: { width: (m.lessons.length ? d / m.lessons.length * 100 : 0) + '%' } })), h('span', { class: 'acc-meta' }, d + ' / ' + m.lessons.length)),
      h('p', { class: 'small muted' }, m.blurb), h('div', { class: 'acc-list' }, m.lessons.map(l => lessonLink(l))),
      hasProgress(m) ? h('div', { class: 'acc-reset' }, ui.btn('Reset module progress', () => askResetModule(m), 'sec sm bad')) : null));
  });
}

/* ---------- sidebar: collapsible modules, resizable, hideable; a drawer on phones ---------- */
const openMods = new Set(); let autoOpened = null;
const SIDE_W = 292;
/* simple line icons (follow the text colour) */
const ICONS = {
  settings: 'M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2zM12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6z',
  moon: 'M20 14.5A8 8 0 0 1 9.5 4 8 8 0 1 0 20 14.5z',
  sun: 'M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8zM12 2v2M12 20v2M2 12h2M20 12h2M5 5l1.4 1.4M17.6 17.6L19 19M5 19l1.4-1.4M17.6 6.4L19 5',
  contrast: 'M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18zM12 3v18M12 7h4M12 12h6M12 17h4',
  collapse: 'M11 17l-5-5 5-5M18 17l-5-5 5-5',
  menu: 'M4 7h16M4 12h16M4 17h16',
  close: 'M6 6l12 12M18 6L6 18',
  map: 'M9 4L3 6v14l6-2 6 2 6-2V4l-6 2zM9 4v14M15 6v14',
};
const icon = name => sv('svg', { viewBox: '0 0 24 24', 'aria-hidden': 'true' }, sv('path', { d: ICONS[name] }));
const modNum = m => String(m.num).padStart(2, '0');
function iconBtn(label, title, fn, cls = '') { return h('button', { class: 'icb ' + cls, type: 'button', title, 'aria-label': title, onclick: fn }, label); }
function renderSide() {
  const side = document.getElementById('side'); const cur = (location.hash.match(/^#\/lesson\/([^\/]+)/) || [])[1];
  const scroll = side.scrollTop;
  side.innerHTML = '';
  if (cur && cur !== autoOpened && LML.byId[cur] && LML.byId[cur].module) { openMods.add(LML.byId[cur].module.id); autoOpened = cur; }
  const total = LML.flat.length, done = LML.flat.filter(l => lessonState(l).complete).length; const dark = document.documentElement.dataset.theme === 'dark';
  side.append(
    h('div', { class: 'side-head' }, h('a', { class: 'brand', href: '#/', onclick: closeDrawer }, 'AI Engineer ', h('span', {}, 'Academy')),
      h('div', { class: 'side-icons' }, iconBtn(icon('settings'), 'Settings', openSettings), iconBtn(icon(dark ? 'sun' : 'moon'), dark ? 'Light theme' : 'Dark theme', toggleTheme), iconBtn(icon('collapse'), 'Hide sidebar', () => setSideHidden(true), 'desktop-only'))),
    h('div', { class: 'side-mode' }, modeSwitch()),
    h('div', { class: 'pbar' }, h('i', { style: { width: (total ? done / total * 100 : 0) + '%' } })), h('div', { class: 'ptxt' }, h('span', {}, done + ' / ' + total + ' lessons'), h('span', {}, Math.round(total ? done / total * 100 : 0) + '%')));
  LML.modules.forEach(m => {
    const d = h('details', { class: 'navacc', open: openMods.has(m.id) }, h('summary', {}, h('span', { class: 'acc-num' }, modNum(m)), h('span', { class: 'acc-title' }, m.title), h('span', { class: 'acc-meta' }, doneIn(m) + '/' + m.lessons.length)), m.lessons.map(l => lessonLink(l, cur)));
    d.addEventListener('toggle', () => (d.open ? openMods.add(m.id) : openMods.delete(m.id)));
    side.append(d);
  });
  side.scrollTop = scroll;
}
const sideWidth = () => M.clamp(+store.get('sideW', SIDE_W) || SIDE_W, 220, 480);
function applySide() {
  document.body.classList.toggle('side-hidden', !!store.get('sideHidden', false));
  document.documentElement.style.setProperty('--side', sideWidth() + 'px');
}
const refit = () => window.dispatchEvent(new Event('resize'));
function setSideHidden(v) { store.set('sideHidden', v); applySide(); refit(); }
function setSideWidth(w) { store.set('sideW', M.clamp(Math.round(w), 220, 480)); applySide(); }
function closeDrawer() { const s = document.getElementById('side'); if (s) s.classList.remove('open'); document.body.classList.remove('drawer'); }
function toggleDrawer() { document.body.classList.toggle('drawer', document.getElementById('side').classList.toggle('open')); }
function buildChrome() {
  const app = document.querySelector('.app'); if (!app) return;
  const rz = h('div', { class: 'resizer', role: 'separator', tabindex: '0', 'aria-orientation': 'vertical', 'aria-label': 'Resize sidebar: drag, or use the left and right arrow keys', title: 'Drag to resize · double-click to reset' });
  let drag = false;
  rz.addEventListener('pointerdown', e => { drag = true; try { rz.setPointerCapture(e.pointerId); } catch (_) {} document.body.classList.add('resizing'); e.preventDefault(); });
  rz.addEventListener('pointermove', e => { if (drag) setSideWidth(e.clientX); });
  const end = () => { if (!drag) return; drag = false; document.body.classList.remove('resizing'); refit(); };
  rz.addEventListener('pointerup', end); rz.addEventListener('pointercancel', end);
  rz.addEventListener('dblclick', () => { setSideWidth(SIDE_W); refit(); });
  rz.addEventListener('keydown', e => { const d = e.key === 'ArrowLeft' ? -16 : e.key === 'ArrowRight' ? 16 : 0; if (d) { e.preventDefault(); e.stopPropagation(); setSideWidth(sideWidth() + d); refit(); } });
  app.append(rz, iconBtn(icon('menu'), 'Show sidebar', () => setSideHidden(false), 'sideopen'), h('div', { class: 'backdrop', onclick: closeDrawer }));
  const bar = document.querySelector('.topbar');
  if (bar) bar.append(h('span', { style: { flex: 1 } }), iconBtn(icon('map'), 'Roadmap', () => { location.hash = '#/roadmap'; }), iconBtn(icon('settings'), 'Settings', openSettings), iconBtn(icon('contrast'), 'Switch theme', toggleTheme));
}

function openSettings() {
  closeDrawer();
  const drafts = {}; Object.keys(PROVIDERS).forEach(p => { drafts[p] = { key: LML.llm.key(p), model: LML.llm.model(p) }; });
  let cur = LML.llm.provider();
  const provider = h('select', { style: { width: '100%' }, 'aria-label': 'API provider' }, Object.entries(PROVIDERS).map(([id, p]) => h('option', { value: id }, p.name)));
  const key = h('input', { type: 'password', autocomplete: 'off', style: { width: '100%' }, 'aria-label': 'API key' });
  const model = h('input', { type: 'text', style: { width: '100%' }, 'aria-label': 'Model' });
  const note = h('p', { class: 'small muted' });
  const keep = () => { drafts[cur] = { key: key.value.trim(), model: model.value.trim() || PROVIDERS[cur].model }; };
  const show = () => { const p = PROVIDERS[cur]; provider.value = cur; key.value = drafts[cur].key; key.placeholder = p.hint; model.value = drafts[cur].model; note.textContent = 'The key is stored only in this browser and is sent only to ' + p.host + ' when you click such a button.'; };
  provider.addEventListener('change', () => { keep(); cur = provider.value; show(); });
  show();
  const save = () => { keep(); show(); store.set('provider', cur); Object.entries(drafts).forEach(([p, d]) => { store.set(slot('apikey', p), d.key); store.set(slot('model', p), d.model); }); LML.toast('Saved'); };
  /* reset one module: only modules with saved progress are listed */
  const started = LML.modules.filter(hasProgress); const here = session && LML.byId[session.id].module;
  const modSel = ui.select(started.map(m => [m.id, modNum(m) + ' · ' + m.title]), started.includes(here) ? here.id : started[0] && started[0].id);
  modSel.setAttribute('aria-label', 'Module to reset');
  const modReset = h('div', { class: 'row modreset' }, modSel, ui.btn('Reset module', () => {
    const m = started.find(x => x.id === modSel.value); if (!m || !askResetModule(m)) return;
    modSel.selectedOptions[0].remove(); started.splice(started.indexOf(m), 1); paintReset();
  }, 'sec bad'));
  const noProgress = h('p', { class: 'small muted' }, 'No saved progress yet.');
  const paintReset = () => { modReset.style.display = started.length ? '' : 'none'; noProgress.style.display = started.length ? 'none' : ''; };
  paintReset();
  modal([h('h2', {}, 'Settings'),
    h('p', { class: 'small muted' }, 'Everything works without a key. If you add an API key, a few playgrounds (prompting, structured outputs) get a "Run on a real model" button.'),
    h('label', { class: 'small' }, 'Provider'), provider,
    h('label', { class: 'small' }, 'API key'), key, ui.toggle('Show key', false, v => { key.type = v ? 'text' : 'password'; }), h('div', {}, h('label', { class: 'small' }, 'Model')), model, note,
    h('div', { class: 'row' }, ui.btn('Save', save)),
    h('h3', { class: 'sethead' }, 'Progress'),
    h('p', { class: 'small muted' }, 'Saved automatically in this browser.'),
    modReset, noProgress,
    h('div', { class: 'row' }, ui.btn('Reset all progress', () => { if (confirm('Erase all course progress?')) { progress = {}; store.set('progress', {}); store.del('last'); reload(); started.length = 0; paintReset(); LML.toast('Progress reset'); } }, 'sec bad'))]);
}
function toggleTheme() { const d = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'; document.documentElement.dataset.theme = d; store.set('theme', d); reload(); }

function route() {
  const hash = location.hash.slice(1) || '/'; const m = hash.match(/^\/lesson\/([^\/]+)(?:\/([\w-]+))?$/);
  const lesson = m && LML.byId[m[1]] && LML.byId[m[1]].learn ? LML.byId[m[1]] : null;
  if (!(lesson && session && session.id === lesson.id)) { runCleanups(); session = null; updateLessonStatus = null; }
  closeDrawer();
  if (lesson) { renderLesson(lesson, m[2]); store.set('last', location.hash); }
  else if (hash === '/roadmap' && LML.pages.roadmap) { const v = document.getElementById('view'); v.innerHTML = ''; LML.pages.roadmap(v); }
  else renderHome();
  renderSide(); window.scrollTo(0, 0);
}
function reload() { runCleanups(); session = null; route(); }

LML.start = () => {
  const qm = new URLSearchParams(location.search).get('mode'); if (qm === 'simple' || qm === 'full') store.set('mode', qm);
  rebuildFlat(); LML.attachImpls(); progress = loadProgress();
  /* another tab saved or reset progress: pick it up, so this tab does not write the old state back */
  window.addEventListener('storage', e => {
    if (e.key !== 'lml.progress') return;
    progress = loadProgress(); renderSide(); updateLessonStatus && updateLessonStatus();
    if (!session && location.hash !== '#/roadmap') renderHome();
  });
  const saved = store.get('theme', null) || (window.matchMedia && matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
  document.documentElement.dataset.theme = saved;
  applySide(); buildChrome();
  document.getElementById('menuBtn').onclick = toggleDrawer;
  document.addEventListener('keydown', e => { if (e.key === 'Escape') { closeDrawer(); const md = document.getElementById('modal'); if (md) md.classList.add('hidden'); } });
  window.addEventListener('hashchange', route);
  document.addEventListener('keydown', e => {
    if (!session || e.altKey || e.ctrlKey || e.metaKey || /INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) return;
    const to = e.key === 'ArrowRight' ? session.nextHref : e.key === 'ArrowLeft' ? session.prevHref : null; if (to) location.hash = to;
  });
  route();
};
LML.lessonState = lessonState;
})();
