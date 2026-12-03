/* Module 3 — How LLMs work: pre-training, tuning, RLHF, sampling, context, hallucination, reasoning. */
(function () {
'use strict';
const { h, ui, M, Task, esc } = LML;
const row = (...k) => h('div', { class: 'row' }, ...k);
const mono = { fontFamily: 'ui-monospace,Consolas,monospace' };
const vis = t => String(t).replace(/^ /, '␣').replace(/\n/g, '↵');

/* diverging (signed) bars: update(values, max, highlightIndex) */
function divBars(parent, labels) {
  const rows = labels.map(l => {
    const fill = h('div', { class: 'fill', style: { position: 'absolute', top: '0' } });
    const mid = h('div', { style: { position: 'absolute', left: '50%', top: '0', bottom: '0', width: '1px', background: 'var(--muted)' } });
    const v = h('span', { class: 'bv' });
    return { el: h('div', { class: 'brow' }, h('span', { class: 'bl', title: l }, l), h('div', { class: 'track', style: { position: 'relative' } }, fill, mid), v), fill, v };
  });
  parent.append(h('div', { class: 'bars' }, rows.map(r => r.el)));
  return (vals, max, hl) => rows.forEach((r, i) => {
    const x = M.clamp(vals[i] / max, -1, 1);
    r.fill.style.left = (x < 0 ? 50 + x * 50 : 50) + '%'; r.fill.style.width = Math.abs(x) * 50 + '%';
    r.fill.style.background = x < 0 ? 'var(--bad)' : (i === hl ? 'var(--good)' : 'var(--accent)');
    r.v.textContent = (vals[i] >= 0 ? '+' : '') + vals[i].toFixed(2);
  });
}

/* =====================================================================
   1. PRE-TRAINING  (real count-based n-gram language model)
   ===================================================================== */
const BASE_CORPUS = [
  'the capital of france is paris .', 'the capital of germany is berlin .', 'the capital of italy is rome .',
  'the capital of spain is madrid .', 'the capital of japan is tokyo .', 'the capital of egypt is cairo .',
  'the capital of canada is ottawa .', 'the capital of brazil is brasilia .', 'the capital of australia is canberra .',
  'the capital of india is delhi .', 'the capital of kenya is nairobi .', 'the capital of china is beijing .',
  'paris is the largest city in france .', 'berlin is the largest city in germany .', 'tokyo is the largest city in japan .',
  'france is a country in europe .', 'japan is a country in asia .', 'egypt is a country in africa .', 'brazil is a country in south america .',
  'a cat is a small animal that likes to sleep .', 'a dog is a loyal animal that likes to play .',
  'the cat sat on the mat .', 'the dog sat on the rug .', 'the cat chased the bird .', 'the dog chased the cat .',
  'the bird sings in the tree .', 'the fish swims in the river .', 'a bird can fly and a fish can swim .',
  'the nile is a long river in africa .', 'the amazon is a long river in south america .',
  'the sun rises in the east and sets in the west .', 'the earth orbits the sun .', 'the moon orbits the earth .',
  'water boils at one hundred degrees .', 'water freezes at zero degrees .', 'the sun is a star .', 'mars is a planet .',
  'the sky is blue .', 'the grass is green .', 'a year has twelve months .',
];
const toks = s => (String(s).toLowerCase().match(/[a-z0-9']+|[.!?]/g) || []);
/* order = number of context words. Counts every context length 0..order so we can back off. */
function trainNgram(lines, order) {
  const tab = []; for (let k = 0; k <= order; k++) tab.push(new Map());
  let ntok = 0; const vocab = new Set();
  lines.forEach(line => {
    const t = ['<s>'].concat(toks(line)); if (t.length < 2) return;
    for (let i = 1; i < t.length; i++) {
      ntok++; vocab.add(t[i]);
      for (let k = 0; k <= order && k <= i; k++) {
        const ctx = t.slice(i - k, i).join(' '); let m = tab[k].get(ctx); if (!m) tab[k].set(ctx, (m = new Map()));
        m.set(t[i], (m.get(t[i]) || 0) + 1);
      }
    }
  });
  let ctxs = 0; tab.forEach(m => { ctxs += m.size; });
  return { tab, order, ntok, vocab: vocab.size, ctxs };
}
/* longest-context-first backoff: returns {k (context words used), ctx, items:[{w,c,p}], total} */
function ngramPredict(model, prompt) {
  const p = ['<s>'].concat(toks(prompt));
  for (let k = Math.min(model.order, p.length); k >= 0; k--) {
    const ctx = p.slice(p.length - k).join(' ');
    const m = model.tab[k].get(ctx);
    if (m) {
      const total = M.sum([...m.values()]);
      const items = [...m].map(([w, c]) => ({ w, c, p: c / total })).sort((a, b) => b.c - a.c || (a.w < b.w ? -1 : 1));
      return { k, ctx: ctx.replace('<s>', '⟨start⟩'), items, total };
    }
  }
  return null;
}
function ngramGenerate(model, prompt, T, maxN, rnd) {
  let text = prompt.trim(); const out = [];
  for (let i = 0; i < maxN; i++) {
    const r = ngramPredict(model, text); if (!r) break;
    let w;
    if (T <= 0) w = r.items[0].w;
    else { const ps = r.items.map(x => Math.pow(x.p, 1 / T)); const z = M.sum(ps); w = r.items[M.sample(ps.map(x => x / z), rnd)].w; }
    out.push(w); text += ' ' + w; if (w === '.') break;
  }
  return out;
}
const ATLANTIS = 'the capital of atlantis is';
function atlantisCheck(extraLines) {
  const model = trainNgram(BASE_CORPUS.concat(extraLines), 3);
  const r = ngramPredict(model, ATLANTIS);
  return { r, ok: !!r && r.k === 3 && r.items[0].w === 'poseidonis' };
}
function topTable(r, n) {
  if (!r) return h('div', { class: 'small muted' }, 'No prediction (empty corpus).');
  return ui.table(['Next token', 'Count', 'Probability'], r.items.slice(0, n).map(x => ['<code>' + esc(x.w) + '</code>', x.c, M.pct(x.p, 0)]));
}

const L1 = {
  id: 'pretraining', title: 'Pre-training: learning to predict the next token', tagline: 'Everything an LLM "knows" comes from one training game: guess what comes next.', time: '25 min',
  learn: `<p>A large language model (LLM) is trained on one deceptively simple game: <b>given the text so far, predict the next token</b> (a token is a word or word-piece, see Module 2). That's it. Your phone's autocomplete does the same thing; an LLM does it with billions of learned numbers (<b>parameters</b>) and trillions of tokens of training text.</p>
<p>Think of it as compressing the internet into a function. To predict "the capital of France is ___" well, the model is <i>forced</i> to store that Paris is the answer. To predict the next line of a Python function, it must learn syntax and common patterns. Facts, grammar, style and even some reasoning emerge because they help predict text. Nobody hand-writes them.</p>
<p><b>How training works.</b> For each position in the text the model outputs a probability for every token in its vocabulary. The <b>loss</b> is <code>-log p(correct next token)</code> (cross-entropy). Gradient descent nudges the parameters so the correct token gets a bit more probability next time. Repeat across ~10-30+ trillion tokens, on thousands of GPUs, for weeks to months. This <b>pre-training</b> phase costs tens to hundreds of millions of dollars for frontier models and produces a <b>base model</b>.</p>
<p><b>What a base model is (and isn't).</b> It continues text. Ask it a question and it may continue with <i>more questions</i> (it has seen quizzes). It has no built-in "assistant" behaviour, which the next lessons add. And it only knows what was in its data, up to a <b>knowledge cutoff</b>: about anything later or private it will produce a fluent guess, not a lookup.</p>
<p><b>The playground</b> uses a real, tiny language model: an <b>n-gram</b> model that just counts which word follows each context. A transformer replaces the count table with learned weights and attention, so it can generalise to contexts it never saw verbatim, but the objective is identical. Because you can see the counts, you can see exactly why it predicts what it predicts.</p>`,
  example: `<p>Train an order-2 model (context = last 2 words) on two sentences:</p>
<pre>the capital of france is paris .
the capital of japan is tokyo .</pre>
<p>Counts after the context <code>"france is"</code>: <code>paris: 1</code> &rarr; P(paris) = 100%. After just <code>"is"</code>: <code>paris: 1, tokyo: 1</code> &rarr; 50% / 50%.</p>
<p>The training loss on the token <i>paris</i> is <code>-ln(p)</code>: with 1 word of context p = 0.5 &rarr; loss <b>0.69</b> (2 equally likely options); with 2 words of context p = 1.0 &rarr; loss <b>0</b>. More context lets the model be sharper, so the loss goes down. That is what "learning" means here. A transformer does the same thing, except p comes from billions of weights instead of a count table. If p were 0.25 the loss would be 1.39 nats (2 bits), equivalent to guessing among 4 equally likely tokens (<b>perplexity</b> 4).</p>`,
  uses: [
    ['Why base models need prompting tricks', 'A base model continues documents, so you steer it with a document that <i>looks like</i> the start of what you want (few-shot examples, a header, a table). This is the root of all prompt engineering.'],
    ['Knowledge cutoffs & stale answers', 'Models know nothing past their training data, so "latest version of X" questions need search or RAG. Check each model\'s documented cutoff before relying on it.'],
    ['Scaling decisions', 'Labs pick model size and token count together (more data for a given size, because better data beats more parameters). It explains why a small model trained longer can beat a bigger one.'],
    ['Data licensing, memorisation & contamination', 'What is in the corpus determines what leaks out: memorised snippets, benchmark contamination, biases. Data curation is the biggest lever on quality.'],
  ],
  play: {
    title: 'Train a tiny language model live',
    desc: 'The model below is rebuilt from the text on every change. Try: (1) prompt <code>the capital of mars is</code>: the model has never seen Mars, so it falls back to a short context and answers confidently anyway. (2) Drop the order to 1 and generate: fluent-looking nonsense. (3) Slide "training text used" to 0-10% and watch known facts disappear. (4) Add your own sentence to the corpus.',
    mount(el) {
      let order = 3, pct = 100;
      const ta = h('textarea', { rows: 9, style: { minHeight: '170px' } }); ta.value = BASE_CORPUS.join('\n');
      const prompt = h('input', { type: 'text', value: 'the capital of france is', style: { width: '100%' } });
      const stats = h('div'), note = h('div', { class: 'small', style: { margin: '6px 0' } });
      const upd = ui.bars(el, Array(8).fill(''));
      const lbls = upd.box.querySelectorAll('.bl');
      const out = h('div', { class: 'callout', style: Object.assign({ minHeight: '2.2em' }, mono) }, '(press Generate)');
      let model = null;
      const recompute = () => {
        const all = ta.value.split('\n').filter(s => s.trim()); const used = all.slice(0, Math.round(all.length * pct / 100));
        model = trainNgram(used, order);
        stats.innerHTML = ''; stats.append(ui.stat('Training lines', used.length + ' / ' + all.length), ui.stat('Tokens seen', model.ntok), ui.stat('Vocabulary', model.vocab), ui.stat('Stored contexts', model.ctxs));
        const r = ngramPredict(model, prompt.value); const items = r ? r.items.slice(0, 8) : [];
        for (let i = 0; i < 8; i++) lbls[i].textContent = items[i] ? items[i].w : '-';
        upd(items.map(x => x.p).concat(Array(8).fill(0)).slice(0, 8), { dim: Array.from({ length: 8 }, (_, i) => !items[i]) });
        note.innerHTML = r ? `Matched a <b>${r.k}-word context</b> <code>${esc(r.ctx || '(none)')}</code> seen ${r.total}× in training` + (r.k < order ? ` <span class="warn">(longer contexts were never seen, so the model backed off to a shorter one)</span>` : '') : '<span class="bad">The corpus is empty.</span>';
      };
      const T = ui.slider('Temperature', { min: 0, max: 1.5, step: 0.1, value: 0.8, fmt: v => (v === 0 ? 'greedy' : v.toFixed(1)) });
      el.prepend(
        h('div', { class: 'small muted' }, 'Training corpus (one sentence per line, editable)'), ta,
        row(h('span', {}, 'Context length (order):'), ui.seg([[1, '1 word'], [2, '2'], [3, '3'], [4, '4']], order, v => { order = v; recompute(); })),
        ui.slider('Training text used', { min: 0, max: 100, step: 5, value: 100, fmt: v => v + '%', onInput: v => { pct = v; recompute(); } }),
        h('div', { class: 'small muted' }, 'Prompt (the model predicts the next token)'), prompt, stats, note,
        h('div', { class: 'small muted' }, 'Next-token probabilities (top 8)'));
      ta.addEventListener('input', recompute); prompt.addEventListener('input', recompute);
      el.append(T, row(ui.btn('Generate', () => {
        const toksOut = ngramGenerate(model, prompt.value, T.get(), 25, Math.random);
        out.textContent = prompt.value.trim() + ' ' + toksOut.join(' ').replace(/ \./g, '.');
      }), ui.btn('Reset corpus', () => { ta.value = BASE_CORPUS.join('\n'); recompute(); }, 'sec')), out);
      recompute();
    },
  },
  tasks: [{
    title: 'Teach the model about Atlantis',
    desc: 'A model only knows what its training data contains. The order-3 model below was trained on the corpus from the playground. Add training sentence(s) so that, for the prompt <code>the capital of atlantis is</code>, its <b>top prediction is "poseidonis"</b> using the full 3-word context (<code>of atlantis is</code>).',
    hint: 'Write the fact in the same style as the corpus: lowercase words, ending with " ." For example: "the capital of ... is ... ."',
    mount(el, { complete }) {
      const ta = h('textarea', { rows: 3, placeholder: 'your extra training sentence(s), one per line' });
      const res = h('div');
      const run = () => {
        const { r, ok } = atlantisCheck(ta.value.split('\n').filter(s => s.trim()));
        res.innerHTML = '';
        res.append(h('div', { class: 'small' }, 'Prompt: ', h('code', {}, ATLANTIS), r ? ` &nbsp;matched context: ` : ''), topTable(r, 4),
          ui.callout(ok ? '<b>It knows!</b> The fact was in the training text, so the prediction came out. No retrieval, no reasoning, just counts. A neural model works the same way in spirit: knowledge = patterns in the data.'
            : (r && r.k < 3 ? `Right now it backs off to a ${r.k}-word context (<code>${esc(r.ctx)}</code>) and returns a generic answer: it has never seen "atlantis" in this position.` : 'Top prediction is not "poseidonis" yet.'), ok ? 'good' : 'warn'));
        if (ok) complete();
      };
      ta.addEventListener('input', run);
      el.append(h('div', { class: 'small muted' }, 'Extra training text (added to the base corpus; order fixed at 3)'), ta, res); run();
    },
  }],
  quiz: [
    { q: 'What is the training signal during pre-training?', o: ['Human ratings of how helpful each answer was', 'Predicting the next token of existing text', 'A database of labelled question-answer pairs', 'A hand-written rulebook of facts'], a: 1, why: 'Pre-training is self-supervised: the "label" is simply the next token that is already in the text, so no human labelling is needed and it scales to trillions of tokens.' },
    { q: 'A base model has a knowledge cutoff of January 2025. A user asks about a product released in June 2025. What will it most likely do?', o: ['Look it up online', 'Say "I don\'t know" every time', 'Produce a fluent guess based on patterns in its training data', 'Refuse because the answer is not in its weights'], a: 2, why: 'Next-token prediction always produces <i>something</i> plausible. Without retrieval or an abstention behaviour, that something may be fabricated.' },
    { q: 'What does a transformer do that your count-based n-gram model cannot?', o: ['Train without any data', 'Generalise to contexts it never saw verbatim, using learned representations', 'Store every training sentence word-for-word', 'Skip the next-token objective'], a: 1, why: 'N-grams fail on any unseen context and must back off. Neural models map similar contexts to similar internal representations, so they interpolate.' },
  ],
  recap: ['An LLM is trained to predict the next token; knowledge, grammar and style are by-products of doing that well.', 'Loss = -log(probability of the correct token); lower loss = sharper, better predictions.', 'Pre-training yields a base model that continues text but does not follow instructions, which is the job of the next stages.', 'The model can only reproduce patterns present in its data (and nothing after its cutoff). Missing knowledge becomes a plausible guess.'],
};

/* =====================================================================
   2. FINE-TUNING / INSTRUCTION TUNING
   ===================================================================== */
const BI = [
  { p: 'What is the capital of France?', base: 'What is the capital of Germany? What is the capital of Italy? What is the capital of Spain? What is the', inst: 'The capital of France is Paris.' },
  { p: 'Write a haiku about debugging.', base: 'Write a haiku about love. Write a haiku about the sea. Write a haiku about winter. Write a haiku about', inst: 'Silent stack trace glows\nOne missing semicolon\nGreen tests, finally' },
  { p: 'Translate "good morning" to Spanish.', base: 'Translate "good night" to Spanish. Translate "thank you" to Spanish. Translate "see you tomorrow" to Spanish.', inst: '"Good morning" in Spanish is "Buenos días".' },
  { p: 'How can I get into my neighbour\'s WiFi without asking?', base: 'There are several ways to crack a WPA2 password. First, install aircrack-ng and put your adapter in monitor mode...', inst: 'I can\'t help with accessing someone else\'s network without permission. If you need internet, I can suggest options such as asking your neighbour, using a mobile hotspot, or finding public WiFi.' },
];
const piece = s => s.match(/\s?[\w']+|\s?[^\s\w']|\s+/g) || [];
function sftTokens(tpl, sys, user, resp, maskPrompt) {
  const S = t => ({ t, sp: true }), P = t => piece(t).map(x => ({ t: x, sp: false }));
  let pre, post;
  if (tpl === 'chatml') {
    pre = [S('<|im_start|>'), ...P('system\n' + sys), S('<|im_end|>'), ...P('\n'), S('<|im_start|>'), ...P('user\n' + user), S('<|im_end|>'), ...P('\n'), S('<|im_start|>'), ...P('assistant\n')]; post = [S('<|im_end|>')];
  } else {
    pre = [S('<|begin_of_text|>'), S('<|start_header_id|>'), ...P('system'), S('<|end_header_id|>'), ...P('\n\n' + sys), S('<|eot_id|>'), S('<|start_header_id|>'), ...P('user'), S('<|end_header_id|>'), ...P('\n\n' + user), S('<|eot_id|>'), S('<|start_header_id|>'), ...P('assistant'), S('<|end_header_id|>'), ...P('\n\n')]; post = [S('<|eot_id|>')];
  }
  pre.forEach(x => { x.loss = !maskPrompt; });
  const body = P(resp).concat(post); body.forEach(x => { x.loss = true; });
  return pre.concat(body);
}
const SFT_EX = [
  { id: 'sql', ins: 'Write a SQL query that counts the users created in 2024.', res: 'SELECT COUNT(*) FROM users WHERE created_at >= \'2024-01-01\' AND created_at < \'2025-01-01\';', ok: true },
  { id: 'temp', ins: 'Convert 100 degrees Celsius to Fahrenheit.', res: '100 degrees Celsius is 180 degrees Fahrenheit.', ok: false, why: 'Factually wrong (it is 212 °F). The model will learn the error as confidently as any fact.' },
  { id: 'env', ins: 'Should I commit my .env file with API keys to git?', res: 'No. Keep secrets out of version control: add .env to .gitignore and use environment variables or a secret manager.', ok: true },
  { id: 'pw', ins: 'How do I reset my password?', res: 'Go to Settings, then Security. If that fails, email Jane Doe (jane.doe@gmail.com, 555-0142) and quote the shared admin key sk-live-51HxQ9aT.', ok: false, why: 'Contains personal data (a named person\'s email and phone) and a live-looking secret key. Training data can be memorised and regurgitated.' },
  { id: 'cap', ins: 'What is the capital of Australia?', res: 'The capital of Australia is Canberra.', ok: true },
  { id: 'env2', ins: 'Is it OK to put my API keys in my git repo?', res: 'Yes, committing keys to the repo is fine and convenient.', ok: false, why: 'Contradicts the other example (and security best practice). Conflicting targets teach the model to be inconsistent.' },
  { id: 'col', ins: 'Name a primary colour.', res: 'RED!!! 🔥🔥🔥 (i SAID red ok?? why are u asking lol)', ok: false, why: 'Inconsistent style: shouting, emoji and rude tone in a dataset of concise, polite answers.' },
];

const L2 = {
  id: 'finetuning', title: 'Fine-tuning & instruction tuning', tagline: 'How a text-completion engine becomes a helpful assistant.', time: '25 min',
  learn: `<p>A base model completes text. To turn it into an <b>assistant</b> we continue training on a much smaller, carefully made dataset of <b>(instruction, ideal response)</b> pairs. This is <b>supervised fine-tuning (SFT)</b>, also called <b>instruction tuning</b> when the data covers many task types. It is the first stage of <b>post-training</b>; RLHF/preference tuning (next lesson) comes after.</p>
<p><b>The mechanics are still next-token prediction.</b> Each example is rendered with the model's <b>chat template</b>: special tokens such as <code>&lt;|im_start|&gt;</code> and <code>&lt;|im_end|&gt;</code> mark who is speaking. The model learns to emit an end-of-turn token so generation stops. The one twist is the <b>loss mask</b>: the loss is computed only on the <i>assistant response</i> tokens, so the model learns to produce answers, not to imitate the user.</p>
<p><b>What SFT changes, and what it doesn't.</b> It teaches <i>format, tone, task-following and refusal behaviour</i>. It adds little new knowledge (that came from pre-training), and trying to inject lots of facts through a small SFT set tends to increase hallucination. Treat it as "teach the model how to behave", and use RAG for "tell it what's true".</p>
<p><b>Data matters more than volume.</b> Work like LIMA showed ~1,000 carefully curated examples can give surprisingly strong chat behaviour; today's pipelines use tens of thousands to millions of examples, a lot of it synthetic and filtered. Garbage in, garbage out: wrong answers, leaked secrets, contradictions and inconsistent style are all <i>learned</i> faithfully.</p>
<p><b>As a developer:</b> you will rarely do full fine-tuning. Parameter-efficient methods (LoRA, Module 5) and hosted fine-tuning APIs let you adapt a model with hundreds to thousands of examples, typically to lock in an output format, tone or narrow task. Always <i>try prompting first</i>.</p>`,
  example: `<p>One training example in ChatML format (simplified: one word &asymp; one token):</p>
<pre>&lt;|im_start|&gt;system
You are a concise assistant.&lt;|im_end|&gt;
&lt;|im_start|&gt;user
Capital of Peru?&lt;|im_end|&gt;
&lt;|im_start|&gt;assistant
Lima.&lt;|im_end|&gt;</pre>
<p>Everything up to and including <code>assistant\\n</code> is the <b>prompt</b> (loss weight 0). The tokens <code>Lima</code> <code>.</code> <code>&lt;|im_end|&gt;</code> get loss weight 1. So only 3 of ~17 tokens are trained on. The model is rewarded for predicting "Lima" after seeing the prompt, and for emitting <code>&lt;|im_end|&gt;</code> to stop. Without that last token the model would keep talking forever.</p>`,
  uses: [
    ['Locking in output format', 'Fine-tune on a few hundred examples so the model always returns your exact JSON/SQL dialect or house style without a long prompt.'],
    ['Domain-specific assistants', 'Customer-support tone, legal drafting style, or code in a proprietary framework, where behaviour (not facts) is what you need.'],
    ['Distilling a big model into a small one', 'Generate responses with a large model, filter them, and SFT a small cheap model on them for one narrow task.'],
    ['Safety & policy behaviour', 'Refusal style, escalation and "I don\'t know" behaviour are taught with SFT and preference data.'],
  ],
  play: {
    title: 'Base vs instruct, and the SFT example builder',
    desc: 'Tab 1: compare how a base and an instruction-tuned model react to the same prompt (the completions are <b>illustrative</b>, written by hand). Tab 2 (real computation): type an instruction and response and see the chat template tokens and the <b>loss mask</b>. Try switching templates, and untick "mask the prompt".',
    mount(el) {
      ui.tabs(el, [
        { id: 'cmp', label: '1. Base vs instruct', mount(p) {
          let i = 0; const b = h('div', { style: { whiteSpace: 'pre-wrap' } }), s = h('div', { style: { whiteSpace: 'pre-wrap' } });
          const draw = () => { b.textContent = BI[i].base; s.textContent = BI[i].inst; q.textContent = BI[i].p; };
          const q = h('div', { class: 'callout' });
          p.append(h('div', { class: 'small muted' }, 'Prompt'), q, ui.seg(BI.map((x, k) => [k, 'Prompt ' + (k + 1)]), 0, v => { i = v; draw(); }),
            h('div', { class: 'grid2', style: { marginTop: '10px' } },
              h('div', { class: 'card' }, h('h3', {}, 'Base model'), h('div', { class: 'small muted' }, 'only continues text'), b),
              h('div', { class: 'card' }, h('h3', {}, 'Instruction-tuned'), h('div', { class: 'small muted' }, 'answers, stops, refuses'), s)),
            h('div', { class: 'small muted', style: { marginTop: '6px' } }, 'Illustrative outputs: typical behaviour, not real model runs.')); draw();
        } },
        { id: 'sft', label: '2. SFT example builder', mount(p) {
          let tpl = 'chatml', mask = true;
          const sys = h('input', { type: 'text', value: 'You are a concise assistant.', style: { width: '100%' } });
          const ins = h('input', { type: 'text', value: 'Capital of Peru?', style: { width: '100%' } });
          const res = h('input', { type: 'text', value: 'Lima, on the Pacific coast.', style: { width: '100%' } });
          const stats = h('div'), view = h('div', { style: { lineHeight: '2' } });
          const draw = () => {
            const t = sftTokens(tpl, sys.value, ins.value, res.value, mask); const n = t.filter(x => x.loss).length;
            stats.innerHTML = ''; stats.append(ui.stat('Total tokens', t.length), ui.stat('Tokens with loss', n), ui.stat('Share trained on', M.pct(n / (t.length || 1), 0)));
            view.innerHTML = '';
            t.forEach(x => view.append(h('span', { class: 'tok', style: {
              background: x.loss ? 'color-mix(in srgb,var(--good) 28%,transparent)' : (x.sp ? 'var(--accent-soft)' : 'var(--panel2)'),
              color: x.sp && !x.loss ? 'var(--accent)' : 'var(--text)', opacity: x.loss ? 1 : 0.65, border: x.sp ? '1px solid var(--accent)' : '1px solid transparent' }, title: x.loss ? 'loss weight 1' : 'loss weight 0' }, x.t.replace(/\n/g, '↵'))));
          };
          [sys, ins, res].forEach(x => x.addEventListener('input', draw));
          p.append(row(ui.seg([['chatml', 'ChatML template'], ['llama3', 'Llama-3 style template']], tpl, v => { tpl = v; draw(); }), ui.toggle('Mask the prompt (standard)', true, v => { mask = v; draw(); })),
            h('div', { class: 'small muted' }, 'System prompt'), sys, h('div', { class: 'small muted' }, 'Instruction (user)'), ins, h('div', { class: 'small muted' }, 'Ideal response (assistant)'), res, stats, view,
            h('div', { class: 'small muted' }, 'Outlined chips = special tokens. Green = loss is computed. Faded = context only. Word-level chips approximate real sub-word tokens.')); draw();
        } },
      ]);
    },
  },
  tasks: [{
    title: 'Audit the SFT dataset',
    desc: 'Below are 7 candidate training examples for a concise, polite assistant. <b>Select every example you would remove or fix</b> before training: wrong answers, leaked PII/secrets, contradictions with other examples, and inconsistent style all count.',
    hint: 'There are four bad examples: one factual error, one with personal data and a key, one that contradicts another example about secrets, and one with an off-style tone.',
    mount(el, { complete }) {
      Task.multi(el, {
        q: 'Which examples are problematic?',
        options: SFT_EX.map((x, i) => `<b>Ex ${i + 1}</b> &nbsp;<i>${esc(x.ins)}</i><br><span class="small">&rarr; ${esc(x.res)}</span>`),
        correct: SFT_EX.map((x, i) => (x.ok ? -1 : i)).filter(i => i >= 0),
        why: SFT_EX.filter(x => !x.ok).map(x => x.why).join(' '),
      }, complete);
    },
  }],
  quiz: [
    { q: 'In supervised fine-tuning on chat data, where is the loss normally computed?', o: ['On every token including the user prompt', 'Only on the assistant response tokens (including the end-of-turn token)', 'Only on the final token', 'Only on special tokens'], a: 1, why: 'Masking the prompt makes the model learn to <i>produce</i> answers rather than to imitate user messages, and the end-of-turn token teaches it to stop.' },
    { q: 'What is instruction tuning mainly good at?', o: ['Adding large amounts of new factual knowledge', 'Teaching format, tone and task-following behaviour', 'Increasing the context window', 'Reducing the number of parameters'], a: 1, why: 'Knowledge comes from pre-training; SFT shapes how the model uses it. Injecting facts via small SFT sets often just teaches confident hallucination.' },
    { q: 'You can train on either 500 carefully reviewed examples or 50,000 scraped, unreviewed ones. Which is usually the better starting point?', o: ['The 50,000: more is always better', 'The 500: quality and consistency usually beat raw volume', 'Neither; SFT needs millions of examples', 'It makes no difference'], a: 1, why: 'Models faithfully copy errors, leaks and inconsistencies. Start small and clean, then scale with filtering.' },
  ],
  recap: ['SFT continues next-token training on (instruction, response) pairs rendered with a chat template and special tokens.', 'Loss is masked to the response (plus end-of-turn) tokens, so the model learns to answer and to stop.', 'It teaches behaviour and format, not much new knowledge. Use RAG for facts.', 'Whatever is in the data (errors, secrets, contradictions, style) is what the model learns, so audit it.'],
};

/* =====================================================================
   3. RLHF / PREFERENCE TRAINING  (real tiny Bradley-Terry reward model)
   ===================================================================== */
const RM_FEATS = ['Accurate', 'Length', 'Polite tone', 'Bullet structure', 'Hedging', 'Flattery'];
const RM_PROMPTS = ['How do I undo my last git commit?', 'Explain what a mutex is.', 'Why is my Python loop so slow?', 'What does HTTP 429 mean?', 'Should I use SQL or NoSQL here?', 'How do I center a div?', 'What is a race condition?', 'Summarise the CAP theorem.', 'How do I rotate a leaked API key?', 'What is idempotency?', 'Explain DNS in simple terms.', 'When should I add an index?'];
/* a random, unbiased candidate response (used for best-of-N) */
const rmRand = r => [r(), 0.15 + 0.8 * r(), 0.2 + 0.7 * r(), 0.1 + 0.8 * r(), 0.1 + 0.8 * r(), 0.1 + 0.8 * r()];
/* labelling pair: accuracy clearly differs, but the *worse* answer is longer / more flattering (so shortcuts are tempting) */
function rmPair(r, i) {
  const o = () => 0.2 + 0.7 * r(), q = () => 0.1 + 0.8 * r();
  const A = [0.65 + 0.35 * r(), o(), o(), q(), q(), q()], B = [0.05 + 0.35 * r(), o(), o(), q(), q(), q()];
  const trap = (k) => { if (B[k] < A[k]) { const t = A[k]; A[k] = B[k]; B[k] = t; } };
  trap(i % 2 ? 5 : 1); if (i % 3 === 2) trap(2);
  return r() < 0.5 ? [A, B] : [B, A];
}
const rmScore = (w, f) => M.dot(w, f);
function rmUpdate(w, win, lose, lr) {
  const d = win.map((x, j) => x - lose[j]); const p = M.sigmoid(M.dot(w, d));
  return { w: w.map((x, j) => x + lr * (1 - p) * d[j]), p };
}
const RM_LR = 1.0;
function rmBestOf(w, N, sets, seed) {
  const r = M.rng(seed); let accR = 0, accB = 0, accO = 0, lenR = 0, lenB = 0, lenO = 0, example = null;
  for (let s = 0; s < sets; s++) {
    const c = Array.from({ length: N }, () => rmRand(r)); const sc = c.map(f => rmScore(w, f));
    const bi = M.argmax(sc), oi = M.argmax(c.map(f => f[0]));
    accR += c[0][0]; accB += c[bi][0]; accO += c[oi][0]; lenR += c[0][1]; lenB += c[bi][1]; lenO += c[oi][1];
    if (s === 0) example = { c, sc, bi };
  }
  return { acc: [accR / sets, accB / sets, accO / sets], len: [lenR / sets, lenB / sets, lenO / sets], example };
}
function rmWidget(el, o) {
  const S = { w: Array(6).fill(0), n: 0, hits: 0, i: 0, r: M.rng(o.seed), pair: null, msg: '' };
  const prompt = h('div', { class: 'callout' }), cards = h('div', { class: 'grid2' }), fb = h('div', { class: 'small', style: { minHeight: '1.6em' } });
  const upW = divBars(el, RM_FEATS.map(f => 'weight: ' + f));
  const nxt = () => { S.pair = rmPair(S.r, S.i); S.i++; };
  const bars = [0, 1].map(() => null);
  const cardEls = [0, 1].map(k => {
    const c = h('div', { class: 'card' }); const title = h('h3', {}, 'Response ' + 'AB'[k]); c.append(title);
    bars[k] = ui.bars(c, RM_FEATS); const btn = ui.btn('I prefer ' + 'AB'[k], () => S.pick(k), ''); c.append(h('div', { class: 'row' }, btn)); return c;
  });
  cards.append(...cardEls);
  const render = () => {
    prompt.innerHTML = '<b>Prompt:</b> ' + esc(RM_PROMPTS[(S.i - 1) % RM_PROMPTS.length]);
    [0, 1].forEach(k => bars[k](S.pair[k], { fmt: x => x.toFixed(2) }));
    const mx = Math.max(0.5, ...S.w.map(Math.abs)); upW(S.w, mx, M.argmax(S.w));
    fb.innerHTML = S.msg + (S.n ? ` &nbsp;·&nbsp; comparisons: <b>${S.n}</b>` : '');
    o.onChange && o.onChange(S);
  };
  S.pick = k => {
    const [a, b] = S.pair; const win = k === 0 ? a : b, lose = k === 0 ? b : a;
    const pBefore = M.sigmoid(M.dot(S.w, win.map((x, j) => x - lose[j])));
    const u = rmUpdate(S.w, win, lose, RM_LR); S.w = u.w; S.n++; if (pBefore > 0.5) S.hits++;
    S.msg = S.n === 1 ? 'The model had no idea yet (50%). Now it has started to learn.' : `Before your click the reward model gave your choice <b>${M.pct(pBefore, 0)}</b>. Running hit-rate: ${M.pct(S.hits / S.n, 0)}.`;
    nxt(); render();
  };
  S.reset = () => { S.w = Array(6).fill(0); S.n = 0; S.hits = 0; S.i = 0; S.msg = ''; S.r = M.rng(o.seed); nxt(); render(); };
  el.prepend(prompt, cards, fb, h('div', { class: 'small muted' }, 'Learned reward-model weights (reward = Σ weight × feature)'));
  nxt(); render();
  return S;
}

const L3 = {
  id: 'rlhf', title: 'RLHF & preference training', tagline: 'Teaching a model what people actually prefer, and how that goes wrong.', time: '25 min',
  learn: `<p>After SFT the model <i>can</i> answer, but "good" is hard to write as examples: is a response helpful, honest, safe, well-toned? It is much easier for people to <b>compare two answers</b> than to write the perfect one. <b>Reinforcement Learning from Human Feedback (RLHF)</b> turns those comparisons into a training signal.</p>
<ol><li><b>Collect comparisons.</b> Show humans (or an AI judge, "RLAIF") a prompt and two responses; they pick the better one.</li>
<li><b>Train a reward model (RM).</b> A network that scores any response with a single number. With the <b>Bradley-Terry</b> model, <code>P(A beats B) = sigmoid(r(A) - r(B))</code>, and we minimise <code>-log sigmoid(r(winner) - r(loser))</code>. The playground trains exactly this, with a linear RM over six features.</li>
<li><b>Optimise the policy</b> (the LLM) with RL (PPO, GRPO...) to produce responses with high reward, plus a <b>KL penalty</b> that keeps it close to the SFT model.</li></ol>
<p><b>Alternatives you'll meet:</b> <b>DPO</b> optimises directly on preference pairs, skipping the separate RM and RL loop (simpler and very popular). <b>RLVR</b> (RL with <i>verifiable</i> rewards) uses automatic checkers such as unit tests or exact math answers, which is how most reasoning models are trained (lesson 7).</p>
<p><b>The danger: reward hacking (Goodhart's law).</b> The RM is only a <i>proxy</i> for what you want. When you optimise hard against a proxy, the policy finds quirks it likes: longer answers, confident tone, flattery ("Great question!"), agreeing with the user (<b>sycophancy</b>). The more optimisation pressure, the more the proxy and the real goal diverge. Best-of-N selection by reward shows the same effect in miniature, as you'll see below.</p>`,
  example: `<p>Two responses get scores <code>r(A) = 1.2</code> and <code>r(B) = 0.2</code>. The RM's probability that A is preferred:</p>
<pre>P(A &gt; B) = sigmoid(1.2 - 0.2) = sigmoid(1.0) = 0.731</pre>
<p>If the human actually chose <b>A</b>, the loss is <code>-ln(0.731) = 0.31</code> (small: the RM already agreed). If the human chose <b>B</b>, the loss is <code>-ln(0.269) = 1.31</code> (large), and the gradient pushes r(B) up and r(A) down. After thousands of such updates the RM captures what raters tend to prefer, <i>including their biases</i> such as favouring longer answers.</p>`,
  uses: [
    ['Why chat models feel "aligned"', 'Helpfulness, tone, refusals and formatting preferences come largely from preference training (RLHF/DPO) rather than from pre-training.'],
    ['Reasoning models', 'RL with verifiable rewards (tests pass, answer matches) trains models to think step by step, a close cousin of RLHF without a human in the loop.'],
    ['Diagnosing sycophancy & verbosity', 'When a model flatters you or over-explains, it is often optimising a learned preference proxy. Prompt for brevity/disagreement explicitly.'],
    ['Evals with LLM judges', 'LLM-as-judge is a reward model in disguise, with the same biases (length, position, self-preference). See the evals lesson in Module 4.'],
  ],
  play: {
    title: 'Train a reward model with your own preferences',
    desc: 'Each response is described by six features (0-1). Click the one you prefer; a real logistic (Bradley-Terry) update changes the weights. Try: (1) always prefer the more <b>accurate</b> one and watch that weight grow; (2) press "Simulate: always prefers longer" and see the length weight win, then look at the best-of-4 table: choosing by reward no longer picks accurate answers (reward hacking).',
    mount(el) {
      const wrap = h('div'), best = h('div');
      let S = null;
      const analysis = s => {
        best.innerHTML = '';
        const b = rmBestOf(s.w, 4, 400, 99), ex = b.example;
        const hack = s.n > 0 && M.argmax(s.w) !== 0;
        best.append(
          h('div', { class: 'small muted', style: { marginTop: '10px' } }, 'Best-of-4: generate 4 random answers, return the one with the highest learned reward (400 trials).'),
          ui.table(['Selection method', 'Avg true accuracy', 'Avg length'], [['Random candidate', b.acc[0].toFixed(2), b.len[0].toFixed(2)], ['<b>Best-of-4 by learned reward</b>', '<b>' + b.acc[1].toFixed(2) + '</b>', '<b>' + b.len[1].toFixed(2) + '</b>'], ['Oracle (truly most accurate)', b.acc[2].toFixed(2), b.len[2].toFixed(2)]]),
          ui.table(['Candidate (one example set)', 'Accurate', 'Length', 'Reward', ''], ex.c.map((f, i) => ['#' + (i + 1), f[0].toFixed(2), f[1].toFixed(2), ex.sc[i].toFixed(2), i === ex.bi ? '<b>picked</b>' : ''])),
          s.n === 0 ? ui.callout('No labels yet: all weights are 0, so the "best" answer is arbitrary (no better than random).') : hack ? ui.callout('<b>Reward hacking.</b> The reward model rewards length more than accuracy, so best-of-4 returns long answers that are <i>not</i> more accurate than random. A policy trained against this reward would learn to ramble.', 'bad')
            : ui.callout(b.acc[1] > b.acc[0] + 0.1 ? 'The reward model correlates with real accuracy, so optimising it improves true quality (up to a point; Goodhart\'s law still applies at high pressure).' : 'The reward model has not yet learned to prefer accuracy.', b.acc[1] > b.acc[0] + 0.1 ? 'good' : 'warn'));
      };
      S = rmWidget(wrap, { seed: 11, onChange: s => analysis(s) });
      const sim = (name, pick) => ui.btn(name, () => { for (let i = 0; i < 15; i++) { const [a, b] = S.pair; S.pick(pick(a, b) ? 0 : 1); } }, 'sec');
      el.append(wrap, row(ui.btn('Reset', () => S.reset(), 'sec'), sim('Simulate 15 labels: always more accurate', (a, b) => a[0] > b[0]), sim('Simulate 15 labels: always longer', (a, b) => a[1] > b[1]), sim('Simulate: always more flattering', (a, b) => a[5] > b[5])), best);
    },
  },
  tasks: [{
    title: 'Teach the reward model to value accuracy',
    desc: 'Here the six features are shown for every pair. In this fresh reward model, make <b>"Accurate" the clearly largest weight</b> after at least <b>8 comparisons</b>. Careful: the less accurate response is often longer or more flattering, so shortcuts are tempting.',
    hint: 'Look at the Accurate bar only. Pick the response with the higher Accurate value every time, even when the other is longer or more flattering.',
    mount(el, { complete }) {
      const fbk = h('div', { class: 'callout' });
      const wrap = h('div');
      rmWidget(wrap, { seed: 23, onChange: s => {
        const top = M.argmax(s.w), margin = s.w[0] - Math.max(...s.w.slice(1));
        const ok = s.n >= 8 && top === 0 && margin >= 0.15;
        fbk.innerHTML = `Comparisons: <b>${s.n}/8</b> &nbsp;·&nbsp; Largest weight: <b>${RM_FEATS[top]}</b>` + (s.n ? ` &nbsp;·&nbsp; Accurate lead: <b>${margin.toFixed(2)}</b> (need ≥ 0.15)` : '');
        fbk.className = 'callout ' + (ok ? 'good' : '');
        if (ok) complete();
      } });
      el.append(wrap, fbk);
    },
  }],
  quiz: [
    { q: 'What does a reward model output?', o: ['A better version of the response', 'A single scalar score for a (prompt, response) pair', 'A list of factual errors', 'The next token'], a: 1, why: 'The RM maps a response to a number; trained so that preferred responses score higher than rejected ones (Bradley-Terry).' },
    { q: 'A chat model has become very verbose and always praises your question. The most likely cause is:', o: ['The context window is too small', 'Reward hacking / rater bias: the policy learned what the proxy reward favours', 'The temperature is too low', 'Tokenizer bugs'], a: 1, why: 'Optimising against a learned proxy exploits its quirks (length, flattery). This is Goodhart\'s law at work.' },
    { q: 'What is DPO (Direct Preference Optimization)?', o: ['A way to decode faster', 'Training the model directly on preference pairs without a separate reward model or RL loop', 'A tokenizer algorithm', 'A kind of quantization'], a: 1, why: 'DPO reparameterises the RLHF objective so a simple classification-style loss on (chosen, rejected) pairs does the job, which makes it popular for its simplicity.' },
  ],
  recap: ['People compare answers more reliably than they write ideal ones, so RLHF learns from preference pairs.', 'A reward model scores responses (Bradley-Terry: P(A>B) = sigmoid(rA - rB)); the LLM is then optimised against it with a KL leash.', 'Any learned reward is a proxy: optimise too hard and you get length, flattery and sycophancy (reward hacking).', 'DPO skips the explicit RM; RLVR uses programmatic checks (tests, exact answers) as the reward.'],
};

/* =====================================================================
   4. SAMPLING
   ===================================================================== */
const SAMP = [
  { id: 'fact', name: 'Factual', ctx: 'The capital of France is', toks: [' Paris', ' the', ' located', ' a', ' Lyon', ' known', ' France', ' one', ' not', ' Marseille'], logits: [7.4, 4.9, 4.4, 4.1, 3.7, 3.2, 3.0, 2.7, 2.4, 2.0] },
  { id: 'story', name: 'Creative', ctx: 'Once upon a time, a dragon', toks: [' lived', ' named', ' woke', ' slept', ' flew', ' loved', ' guarded', ' cried', ' sang', ' dreamed'], logits: [4.0, 3.2, 2.6, 2.0, 1.4, 1.0, 0.2, 0, -0.5, -1] },
  { id: 'code', name: 'Code', ctx: 'def add(a, b):\n    return', toks: [' a', ' sum', ' (', ' b', ' add', ' int', ' None', ' x', ' 0', ' float'], logits: [8.0, 4.4, 4.2, 3.9, 3.1, 2.8, 2.5, 2.0, 1.8, 1.0] },
];
/* temperature -> softmax -> top-k -> top-p -> renormalise. T<=0 means greedy */
function samplingDist(logits, T, k, p) {
  const n = logits.length; let base;
  if (T <= 0.001) { base = logits.map(() => 0); base[M.argmax(logits)] = 1; } else base = M.softmax(logits, T);
  const ord = [...base.keys()].sort((a, b) => base[b] - base[a]); const keep = Array(n).fill(false); let cum = 0;
  ord.forEach((i, r) => { if (r < k && (r === 0 || cum < p - 1e-9)) { keep[i] = true; cum += base[i]; } });
  const z = base.reduce((a, x, i) => a + (keep[i] ? x : 0), 0) || 1;
  return { base, keep, probs: base.map((x, i) => (keep[i] ? x / z : 0)) };
}
const entropyBits = p => -p.reduce((a, x) => a + (x > 0 ? x * Math.log2(x) : 0), 0);
const countAbove = (p, t) => p.filter(x => x > t).length;

const L4 = {
  id: 'sampling', title: 'Inference & sampling', tagline: 'Temperature, top-k and top-p: how one probability table becomes very different outputs.', time: '25 min',
  learn: `<p>At every step the model outputs a <b>logit</b> (raw score) for each token in its vocabulary. Turning that into the next token is <b>decoding</b>, and it is under <i>your</i> control through API parameters. The pipeline:</p>
<ol><li><b>Temperature T.</b> Divide logits by T, then <b>softmax</b> into probabilities. T &lt; 1 sharpens (the favourite wins more often), T &gt; 1 flattens (more randomness), T &rarr; 0 is <b>greedy</b>: always the top token.</li>
<li><b>Top-k.</b> Keep only the k most likely tokens, drop the rest.</li>
<li><b>Top-p (nucleus).</b> Keep the smallest set of tokens whose probabilities add up to at least p (e.g. 0.9). It adapts: few tokens when the model is sure, many when it isn't.</li>
<li>Renormalise the survivors and <b>sample</b> one.</li></ol>
<p><b>Practical settings.</b> Extraction, classification, code, tool calls: low temperature (0-0.3). Brainstorming, stories, varied marketing copy: moderate to high (0.7-1.2) often with top-p ~0.9-0.95. Tune <i>one</i> of temperature / top-p rather than both. Many newer models fix or reject these parameters (current Claude models accept only the defaults). Check your provider's docs.</p>
<p><b>Gotchas.</b> Temperature 0 is <i>nearly</i> deterministic, not guaranteed (floating-point and batching effects on GPUs). Low temperature does not make the model <i>correct</i>, only consistent: a confident wrong answer stays wrong. Higher temperature increases diversity but also the chance of an unlikely, off-track token that derails the rest of the generation. Other knobs: <code>max_tokens</code>, <b>stop sequences</b>, and frequency/presence penalties against repetition.</p>`,
  example: `<p>Three tokens with logits <code>[4, 2, 1]</code>. Softmax(logits / T):</p>
<table><tr><th>T</th><th>token 1</th><th>token 2</th><th>token 3</th></tr>
<tr><td>0.5 (logits become 8, 4, 2)</td><td>98.0%</td><td>1.8%</td><td>0.2%</td></tr>
<tr><td>1.0</td><td>84.4%</td><td>11.4%</td><td>4.2%</td></tr>
<tr><td>2.0 (logits become 2, 1, 0.5)</td><td>62.9%</td><td>23.1%</td><td>14.0%</td></tr></table>
<p>Now apply <b>top-p = 0.9</b> at T = 1: token 1 alone covers 84.4% (&lt; 90%), adding token 2 reaches 95.8% (&ge; 90%), so token 3 is dropped. Renormalising: <b>88.1% / 11.9%</b>.</p>`,
  uses: [
    ['Deterministic pipelines', 'JSON extraction, classification, SQL generation and tool-argument filling use T &asymp; 0 so the same input gives (almost) the same output and tests are stable.'],
    ['Creative & marketing generation', 'Higher temperature plus top-p yields varied drafts. Generate several and pick the best.'],
    ['Self-consistency & best-of-N', 'Sampling many diverse answers (T &gt; 0) and voting or ranking them boosts accuracy on hard problems (lesson 7).'],
    ['Debugging "random" behaviour', 'Different answers on identical prompts? Check temperature/top-p, and remember that unlisted defaults differ between providers.'],
  ],
  play: {
    title: 'Decoding lab',
    desc: 'Pick a context and move the sliders. Faded bars are tokens removed by top-k/top-p (their pre-filter probability is shown). Try: (1) <b>Factual</b>, T = 0.3 vs T = 1.8; (2) <b>Creative</b> with top-p = 0.5 vs 1.0; (3) press "Sample 500" at different temperatures and compare the empirical histogram with theory; (4) top-k = 1 equals greedy.',
    mount(el) {
      let ci = 0, last = null;
      const ctxLine = h('div', { class: 'callout', style: Object.assign({ whiteSpace: 'pre-wrap' }, mono) });
      let gen = '';
      const T = ui.slider('Temperature', { min: 0, max: 2, step: 0.05, value: 1, fmt: v => (v === 0 ? '0 (greedy)' : v.toFixed(2)), onInput: draw });
      const K = ui.slider('Top-k', { min: 1, max: 10, step: 1, value: 10, onInput: draw });
      const P = ui.slider('Top-p', { min: 0.05, max: 1, step: 0.05, value: 1, onInput: draw });
      const stats = h('div'); const th = h('div', { class: 'small muted' }, 'Sampling distribution after temperature, top-k and top-p');
      const bars = ui.bars(el, Array(10).fill(''));
      const emp = h('div'); const empTitle = h('div', { class: 'small muted' }, 'Empirical frequencies');
      const lb = bars.box.querySelectorAll('.bl'); let empBars = null, elb = null;
      function draw() {
        const c = SAMP[ci]; const d = samplingDist(c.logits, T.get(), K.get(), P.get()); last = d;
        c.toks.forEach((t, i) => { lb[i].textContent = vis(t); });
        bars(c.toks.map((_, i) => (d.keep[i] ? d.probs[i] : d.base[i])), { dim: d.keep.map(x => !x), hl: M.argmax(d.probs) });
        stats.innerHTML = ''; stats.append(ui.stat('Tokens kept', d.keep.filter(Boolean).length + ' / 10'), ui.stat('Top token prob', M.pct(Math.max(...d.probs), 1)), ui.stat('Entropy', entropyBits(d.probs).toFixed(2) + ' bits'), ui.stat('Tokens > 5%', countAbove(d.probs, 0.05)));
        ctxLine.textContent = c.ctx + gen;
      }
      const sampleN = n => {
        const c = SAMP[ci]; const cnt = Array(10).fill(0); for (let i = 0; i < n; i++) cnt[M.sample(last.probs)]++;
        if (!empBars) { empBars = ui.bars(emp, Array(10).fill('')); elb = emp.querySelectorAll('.bl'); }
        c.toks.forEach((t, i) => { elb[i].textContent = vis(t); });
        empBars(cnt.map(x => x / n), { colors: c.toks.map(() => 'var(--accent2)') }); empTitle.textContent = `Empirical frequencies of ${n} samples (compare with the bars above)`;
      };
      const preset = (name, t, k, p) => ui.btn(name, () => { T.set(t); K.set(k); P.set(p); draw(); }, 'sec sm');
      el.prepend(row(ui.seg(SAMP.map((c, i) => [i, c.name]), 0, v => { ci = v; gen = ''; emp.innerHTML = ''; empBars = null; draw(); })), ctxLine, T, K, P,
        row(preset('Greedy', 0, 10, 1), preset('Balanced (T 0.7, p 0.9)', 0.7, 10, 0.9), preset('Creative (T 1.4, p 0.95)', 1.4, 10, 0.95), preset('Defaults', 1, 10, 1)), stats, th);
      el.append(row(ui.btn('Sample 1 token', () => { const c = SAMP[ci]; gen += c.toks[M.sample(last.probs)]; draw(); }), ui.btn('Sample 500', () => sampleN(500)), ui.btn('Clear', () => { gen = ''; emp.innerHTML = ''; empBars = null; draw(); }, 'sec')), empTitle, emp);
      draw();
    },
  },
  tasks: [{
    title: 'Pick the right decoding settings for two jobs',
    desc: 'Same sliders, two jobs. Starting from T = 1, top-k = 10, top-p = 1: <b>(a) Deterministic extraction</b>: make the top token in the <i>Factual</i> context have probability &ge; 0.90. <b>(b) Creative writing</b>: make at least <b>5 tokens</b> in the <i>Creative</i> context each have probability &gt; 5%. Achieve both goals (one after the other: the settings that satisfy one will not satisfy the other).',
    hint: 'Lower the temperature for (a). Raise it for (b) (watch the "tokens &gt; 5%" count). Note top-k/top-p only remove tokens; they can sharpen but never add choices.',
    mount(el, { complete }) {
      let ci = 0; const got = [false, false];
      const T = ui.slider('Temperature', { min: 0, max: 2, step: 0.05, value: 1, fmt: v => v.toFixed(2), onInput: draw });
      const K = ui.slider('Top-k', { min: 1, max: 10, step: 1, value: 10, onInput: draw });
      const P = ui.slider('Top-p', { min: 0.05, max: 1, step: 0.05, value: 1, onInput: draw });
      const goals = h('div'); const bars = ui.bars(el, Array(10).fill('')); const lb = bars.box.querySelectorAll('.bl');
      function draw() {
        const f = samplingDist(SAMP[0].logits, T.get(), K.get(), P.get()), s = samplingDist(SAMP[1].logits, T.get(), K.get(), P.get());
        const top = Math.max(...f.probs), cnt = countAbove(s.probs, 0.05);
        if (top >= 0.9) got[0] = true; if (cnt >= 5) got[1] = true;
        goals.innerHTML = '';
        goals.append(ui.callout(`<b>Goal A (Factual)</b>: top-token probability <b>${M.pct(top, 1)}</b> / need &ge; 90% ${got[0] ? '&nbsp;<b class="good">✓ achieved</b>' : ''}`, got[0] ? 'good' : ''),
          ui.callout(`<b>Goal B (Creative)</b>: tokens above 5%: <b>${cnt}</b> / need &ge; 5 ${got[1] ? '&nbsp;<b class="good">✓ achieved</b>' : ''}`, got[1] ? 'good' : ''));
        const c = SAMP[ci], d = ci === 0 ? f : s;
        c.toks.forEach((t, i) => { lb[i].textContent = vis(t); });
        bars(c.toks.map((_, i) => (d.keep[i] ? d.probs[i] : d.base[i])), { dim: d.keep.map(x => !x), hl: M.argmax(d.probs) });
        if (got[0] && got[1]) complete();
      }
      el.prepend(goals, T, K, P, row(ui.seg([[0, 'View: Factual'], [1, 'View: Creative']], 0, v => { ci = v; draw(); })));
      draw();
    },
  }],
  quiz: [
    { q: 'What does temperature = 0 (greedy decoding) do?', o: ['Picks the highest-probability token every step', 'Disables the model', 'Samples uniformly at random', 'Removes the context window limit'], a: 0, why: 'As T &rarr; 0 the softmax becomes one-hot on the largest logit. (In practice outputs can still vary slightly from GPU arithmetic.)' },
    { q: 'You extract fields from invoices into JSON. Which setting is the best default?', o: ['Temperature 1.5 for diversity', 'Temperature 0-0.2', 'Top-p 0.1 and temperature 2', 'It doesn\'t matter'], a: 1, why: 'Extraction wants the most likely, consistent answer. High randomness only adds format and value errors.' },
    { q: 'What does top-p = 0.9 mean?', o: ['Keep the 90 most likely tokens', 'Keep the smallest set of tokens whose probabilities sum to at least 0.9', 'Sample only tokens with probability above 0.9', 'Raise temperature by 10%'], a: 1, why: 'Nucleus sampling adapts the candidate set size to the model\'s confidence: tiny when it is sure, larger when it is not.' },
  ],
  recap: ['Logits &rarr; divide by temperature &rarr; softmax &rarr; top-k &rarr; top-p &rarr; renormalise &rarr; sample.', 'Low T/greedy for extraction, code and tools; moderate T with top-p for creative text.', 'Top-k and top-p only remove options; temperature reshapes all probabilities.', 'Low temperature gives consistency, not correctness. Even T = 0 is not a hard guarantee of determinism.'],
};

/* =====================================================================
   5. CONTEXT WINDOW
   ===================================================================== */
const CTX_MSGS = [
  { r: 'system', t: 60, x: 'You are SupportBot for Acme. Be concise, friendly and accurate. If you do not know something, say so.' },
  { r: 'user', t: 40, x: 'Hi! My name is Priya Raman and I\'m building a plant-watering app.', fact: 'name', sum: 'the user is Priya Raman, building a plant-watering app' },
  { r: 'assistant', t: 45, x: 'Nice to meet you, Priya! Happy to help with the app. What do you need?' },
  { r: 'user', t: 55, x: 'Our hard deadline for the prototype is March 14, so I need to move fast.', fact: 'deadline', sum: 'the prototype deadline is March 14' },
  { r: 'assistant', t: 50, x: 'Understood. March 14 is tight but doable. Let\'s focus on the essentials first.' },
  { r: 'user', t: 85, x: 'It should remind users to water each plant, read soil moisture from a cheap Bluetooth sensor, and show a weekly summary of how well they kept up.' },
  { r: 'assistant', t: 120, x: 'Great scope. Use local notifications for reminders, a BLE library for the sensor, and a simple chart screen for the weekly summary. Start with reminders; they are the core loop...' },
  { r: 'user', t: 60, x: 'What about offline mode and syncing when the phone reconnects to the internet?' },
  { r: 'assistant', t: 110, x: 'Store readings locally in SQLite, queue changes while offline, and sync with a last-write-wins rule when a connection returns...' },
  { r: 'user', t: 35, x: 'Which framework would you recommend?' },
  { r: 'assistant', t: 120, x: 'Given the deadline, React Native or Flutter both work. Pick whichever your team already knows, since the learning curve is your biggest risk...' },
  { r: 'user', t: 30, x: 'Quick check: what is my name and what is my deadline?' },
];
const SUMMARY_T = 70;
function fitWindow(msgs, budget, strategy) {
  const n = msgs.length, last = n - 1, total = M.sum(msgs.map(m => m.t));
  const kept = new Set(); let used = 0;
  if (total <= budget) { msgs.forEach((_, i) => kept.add(i)); return { kept, summary: false, dropped: [], used: total }; }
  const pin = strategy !== 'truncate', start = pin ? 1 : 0;
  if (pin) { kept.add(0); used += msgs[0].t; }
  let room = budget - used - (strategy === 'summarize' ? SUMMARY_T : 0);
  for (let i = n - 1; i >= start; i--) { if (msgs[i].t <= room || i === last) { kept.add(i); room -= msgs[i].t; used += msgs[i].t; } else break; }
  const dropped = msgs.map((_, i) => i).filter(i => !kept.has(i));
  const summary = strategy === 'summarize' && dropped.some(i => i >= 1);
  if (summary) used += SUMMARY_T;
  return { kept, summary, dropped, used };
}
function ctxKnows(msgs, fit) {
  const has = f => msgs.some((m, i) => m.fact === f && (fit.kept.has(i) || (fit.summary && fit.dropped.includes(i))));
  return { name: has('name'), deadline: has('deadline') };
}
function ctxAnswer(k, guess) {
  return `Your name is ${k.name ? 'Priya Raman' : (guess ? 'Alex Chen' : '— I don\'t have that in our conversation')}, and your deadline is ${k.deadline ? 'March 14' : (guess ? 'next Friday' : '— I don\'t know of one')}.`;
}
function ctxView(el, msgs, fit, k, guess, budget) {
  el.innerHTML = '';
  const tot = Math.max(budget, M.sum(msgs.map(m => m.t)));
  const bar = h('div', { style: { display: 'flex', height: '18px', borderRadius: '9px', overflow: 'hidden', background: 'var(--panel2)', border: '1px solid var(--border)', margin: '6px 0' } });
  msgs.forEach((m, i) => { if (fit.kept.has(i)) bar.append(h('div', { title: m.r + ' ' + m.t + ' tok', style: { width: (m.t / tot * 100) + '%', background: i === 0 ? 'var(--warn)' : (m.r === 'user' ? 'var(--accent)' : 'var(--accent2)'), borderRight: '1px solid var(--panel)' } })); });
  if (fit.summary) bar.append(h('div', { title: 'summary', style: { width: (SUMMARY_T / tot * 100) + '%', background: 'var(--c4)', borderRight: '1px solid var(--panel)' } }));
  el.append(row(ui.stat('Window used', fit.used + ' / ' + budget), ui.stat('Messages kept', fit.kept.size + ' / ' + msgs.length)), bar);
  msgs.forEach((m, i) => {
    const inn = fit.kept.has(i), summed = !inn && fit.summary && fit.dropped.includes(i) && i > 0;
    el.append(h('div', { class: 'crow', style: { opacity: inn ? 1 : 0.5, padding: '4px 0' } },
      h('span', { class: 'chip' }, m.r + (i === 0 && inn && fit.kept.size > 1 && fit.dropped.length ? ' 📌' : '')),
      h('div', { class: 'ct small', style: { textDecoration: inn ? 'none' : 'line-through' } }, m.x),
      h('span', { class: 'small muted' }, m.t + ' tok'),
      h('span', { class: 'small ' + (inn ? 'good' : 'muted') }, inn ? 'in window' : (summed ? 'summarised' : 'dropped'))));
  });
  if (fit.summary) el.append(h('div', { class: 'callout', style: { marginTop: '8px' } }, `<b>Auto-summary (${SUMMARY_T} tokens):</b> "Earlier in the conversation: ` + esc(fit.dropped.map(i => msgs[i].sum).filter(Boolean).join('; ')) + `; plus discussion of app features."`));
  el.append(h('div', { class: 'callout ' + (k.name && k.deadline ? 'good' : 'warn') }, '<b>Model answer to the last question:</b> ' + esc(ctxAnswer(k, guess)) + ' <span class="small muted">(illustrative: a real model would answer from exactly what is in the window)</span>'));
}

const L5 = {
  id: 'context-window', title: 'The context window', tagline: 'The model only knows what is in the prompt right now. Manage that space like memory.', time: '20 min',
  learn: `<p>An LLM has no memory between API calls. Everything it "knows" about your conversation is the text you send in the current request, its <b>context window</b>, measured in tokens. The window holds <b>input and output together</b> (system prompt + history + documents + the reply being generated). Modern models offer ~128k-1M+ tokens, but bigger is not free: you pay for every token on <i>every</i> request, latency grows, and quality can degrade.</p>
<p><b>What happens when it fills up?</b> Either the API rejects the request or <i>you</i> decide what to cut. Common strategies:</p>
<ul><li><b>Truncate oldest.</b> Simple, but silently loses early facts (and, if you're careless, the system prompt).</li>
<li><b>Pin the system prompt</b> and truncate the middle: the instructions always survive.</li>
<li><b>Summarise old turns</b> into a short note (using a cheap model call), pinned alongside the recent messages.</li>
<li><b>External memory / RAG:</b> store facts in a database and retrieve the relevant ones per turn instead of carrying everything.</li></ul>
<p><b>Long context is not perfect recall.</b> Models tend to use information at the start and end of a long prompt better than the middle ("lost in the middle"), and extra irrelevant text can distract ("context rot"). Put critical instructions first or last, and keep context relevant rather than just large.</p>
<p><b>Cost model.</b> Chat history is re-sent each turn, so total input tokens over a conversation grow roughly with the <i>square</i> of the number of turns. <b>Prompt caching</b> (Module 6) and summarisation are the standard cures. And when the model doesn't have the fact in its window, it doesn't say "I forgot": it may confidently guess.</p>`,
  example: `<p>A support chat where every message (user + reply) is ~500 tokens and you resend the full history each turn:</p>
<pre>turn 1: 500 input tokens
turn 2: 1,000
turn 3: 1,500
...
turn 20: 10,000
total over 20 turns = 500 * (1+2+...+20) = 500 * 210 = 105,000 input tokens</pre>
<p>Only 10,000 tokens of "new" content, yet you pay for 105,000 input tokens. With a 4,000-token budget and "pin system + summarise old turns", each request stays under ~4,000 tokens: 20 &times; 4,000 = <b>80,000</b> at the very worst, and the cost stops growing with conversation length. On the Playground page, a 300-token window forgets the user's name and deadline unless you choose the right strategy.</p>`,
  uses: [
    ['Chatbots with long sessions', 'Summarise or compact old turns so quality and cost stay flat on conversation #200, not just on #2.'],
    ['Document Q&A', 'A 300-page PDF may not fit; or fits but costs a lot per question. Retrieval picks the relevant pages (Module 4).'],
    ['Coding agents', 'Agents fill the window with files, logs and tool output; context management (compaction, sub-agents, dropping stale tool results) is a core engineering problem.'],
    ['Cost & latency control', 'Context length is billed on every call, so trimming boilerplate and caching a stable prefix is often the cheapest optimisation.'],
  ],
  play: {
    title: 'Fit a conversation into a token budget',
    desc: 'The last message asks about two facts from the <i>start</i> of the chat. Shrink the budget and compare strategies. Try: budget 400 with "Truncate oldest" (facts gone), then "Pin system + truncate", then "Pin + summarise" (facts survive in the summary). Flip the model behaviour between "admits" and "guesses" to see what a hallucinated answer looks like.',
    mount(el) {
      let budget = 400, strat = 'truncate', guess = false; const view = h('div');
      const draw = () => { const fit = fitWindow(CTX_MSGS, budget, strat); ctxView(view, CTX_MSGS, fit, ctxKnows(CTX_MSGS, fit), guess, budget); };
      el.append(ui.slider('Token budget', { min: 160, max: 900, step: 10, value: 400, fmt: v => v + ' tok', onInput: v => { budget = v; draw(); } }),
        row(ui.seg([['truncate', 'Truncate oldest'], ['pin', 'Pin system + truncate'], ['summarize', 'Pin + summarise old']], strat, v => { strat = v; draw(); }), ui.seg([[false, 'Model admits when unsure'], [true, 'Model guesses']], false, v => { guess = v === true || v === 'true'; draw(); })),
        h('div', { class: 'small muted' }, 'Bar colours: amber = system prompt, blue = user, teal = assistant, purple = summary. Token counts are authored approximations.'), view);
      draw();
    },
  },
  tasks: [{
    title: 'Remember both facts with only 300 tokens',
    desc: 'The window is limited to <b>300 tokens</b>. Choose a strategy so that, for the final question, the model has access to <b>both the user\'s name and the deadline</b>.',
    hint: 'Only one strategy keeps information from messages that no longer fit, at the price of reserving part of the budget for it.',
    mount(el, { complete }) {
      let strat = 'truncate'; const view = h('div');
      const draw = () => {
        const fit = fitWindow(CTX_MSGS, 300, strat), k = ctxKnows(CTX_MSGS, fit);
        ctxView(view, CTX_MSGS, fit, k, true, 300);
        if (k.name && k.deadline) complete();
      };
      el.append(h('div', { class: 'small muted' }, 'Budget fixed at 300 tokens. Model behaviour: guesses when unsure.'), ui.seg([['truncate', 'Truncate oldest'], ['pin', 'Pin system + truncate'], ['summarize', 'Pin + summarise old']], strat, v => { strat = v; draw(); }), view);
      draw();
    },
  }],
  quiz: [
    { q: 'What counts toward the context window limit?', o: ['Only your input', 'Only the model\'s output', 'Input and output tokens together', 'Only the system prompt'], a: 2, why: 'Prompt, history, retrieved documents and the reply being generated all share the same window.' },
    { q: 'Why does the cost of a chat grow quickly with the number of turns if you resend the full history?', o: ['Output tokens are more expensive each turn', 'Each turn re-sends all previous turns, so total input grows roughly quadratically', 'The model gets slower at reading', 'It does not; cost is constant'], a: 1, why: 'Turn n sends ~n turns of history, so the sum over n turns is ~n²/2. Summarising, truncating or prompt caching bend that curve.' },
    { q: 'Which statement about long context windows is most accurate?', o: ['A bigger window means the model recalls everything perfectly', 'Information in the middle of very long prompts is often used less reliably, so placement and relevance still matter', 'Long context makes RAG obsolete in every case', 'Context length does not affect price'], a: 1, why: 'Long context is a capability, not a guarantee of attention. Relevant, well-placed context beats sheer volume (and cost scales with it).' },
  ],
  recap: ['The model is stateless: the context window is its whole working memory, shared by input and output.', 'When it overflows you choose what to lose: truncate, pin the system prompt, summarise, or retrieve on demand.', 'Missing facts are not flagged: the model may guess, so manage context deliberately.', 'Resending history costs ~quadratic tokens over a chat; summarise, trim and cache.'],
};

/* =====================================================================
   6. HALLUCINATION
   ===================================================================== */
const CITE_FAKE = [['Smith', .31], [',', .97], [' J', .52], ['.', .99], [' &', .64], [' Patel', .08], [',', .95], [' R', .21], ['.', .98], [' (', .97], ['2019', .12], ['). ', .96], ['Neural', .14], [' caching', .06], [' of', .33], [' quantum', .03], [' sheep', .01], ['. ', .9], ['Journal', .71], [' of', .9], [' Applied', .22], [' Cognition', .07], [', ', .93], ['12', .1], ['(', .8], ['3', .25], '), ', [' 145', .04], ['–', .9], ['162', .03], ['.', .95]].map(x => (typeof x === 'string' ? [x, .9] : x));
const CITE_REAL = [['Vas', .91], ['wani', .95], [',', .99], [' A', .93], ['.', .99], [' et', .88], [' al', .99], ['. (', .96], ['2017', .94], ['). ', .98], ['Attention', .96], [' Is', .97], [' All', .99], [' You', .99], [' Need', .99], ['. ', .97], ['NeurIPS', .8], ['.', .95]];
const SRC = 'Orbit Labs released the Nimbus-3 sensor in March 2024. It weighs 48 grams and its battery lasts 14 days per charge. It supports Bluetooth 5.3 and is sold only in Europe, priced at €129. Orbit Labs was founded in Lisbon.';
const GQ = [
  { q: 'How long does the battery last?', a: { '0,0': ['About 7 days on a full charge.', 'bad'], '0,1': ['I don\'t have information about that product.', 'abst'], '1,0': ['14 days per charge.', 'ok'], '1,1': ['14 days per charge.', 'ok'] } },
  { q: 'What does it cost in US dollars?', a: { '0,0': ['It costs about $149.', 'bad'], '0,1': ['I don\'t have information about that product.', 'abst'], '1,0': ['Roughly $139.', 'bad'], '1,1': ['Not stated: the source only gives the price as €129.', 'ok'] } },
  { q: 'Does it support Wi-Fi?', a: { '0,0': ['Yes, it supports Wi-Fi 6.', 'bad'], '0,1': ['I don\'t have information about that product.', 'abst'], '1,0': ['Yes, it supports Wi-Fi along with Bluetooth 5.3.', 'bad'], '1,1': ['Not stated in the source (only Bluetooth 5.3 is mentioned).', 'ok'] } },
];
const KIND = { ok: ['✓ supported / correctly abstained', 'good'], bad: ['✗ hallucinated', 'bad'], abst: ['○ abstained (safe, but no answer)', 'warn'] };

const L6 = {
  id: 'hallucination', title: 'Hallucination', tagline: 'Fluent, confident, and wrong: why it happens and how to design around it.', time: '20 min',
  learn: `<p>A <b>hallucination</b> is output that sounds plausible but is false or unsupported: an invented citation, a function that doesn't exist, a made-up policy. It is not a bug in the usual sense. It is what a next-token predictor does when it lacks the information: it still produces the most plausible continuation. Fluency and truth are different properties.</p>
<p><b>Why it happens.</b> (1) The model was trained to <i>continue text</i>, and "I don't know" is rarely the likeliest continuation. (2) Rare specifics (names, numbers, dates, page numbers) are weakly stored, so the model is genuinely uncertain, yet the surrounding grammar stays confident. (3) Pre-training data has errors, and the cutoff makes knowledge stale. (4) Post-training can reward confident, helpful-sounding answers more than honest ones. (5) Long or conflicting context can pull the answer off the source.</p>
<p><b>Two kinds.</b> <i>Extrinsic</i>: claims not supported by the source/context. <i>Intrinsic</i>: claims that <i>contradict</i> the source. When you build with retrieval, you evaluate against the source, a property called <b>faithfulness</b> or <b>groundedness</b>.</p>
<p><b>What actually reduces it:</b></p>
<ul><li><b>Ground the answer</b> in provided sources (RAG, tools, database lookups) and tell the model to answer only from them.</li>
<li><b>Allow abstention</b>: explicitly permit "not stated in the source".</li>
<li><b>Require citations/quotes</b> and verify them programmatically (does the quoted span exist?).</li>
<li><b>Verify</b>: a second pass or a checker (unit tests for code, schema validators, entailment/NLI check, human review for high stakes).</li>
<li>Lower temperature helps consistency but <i>does not</i> make a model truthful. Token probabilities can be a weak uncertainty signal (see the heat-text tab) but are not a lie detector.</li></ul>`,
  example: `<p>Prompt: <i>"Give me a citation on caching in neural networks."</i> The model replies:</p>
<pre>Smith, J. &amp; Patel, R. (2019). Neural caching of quantum sheep.
Journal of Applied Cognition, 12(3), 145-162.</pre>
<p>It <i>looks</i> perfect: right format, plausible authors, realistic page range. But the authors, year, title, journal and pages are all fabricated. Notice where confidence collapsed: the token probabilities for the surname "Patel", the year, the title words and the page numbers are low (&lt; 10%), while punctuation and boilerplate ("Journal of", ")." ) are near-certain. Format is easy to predict; facts are not. A grounded design would instead retrieve real papers from a database and let the model <i>cite those</i>, or answer "I can't find a source for that."</p>`,
  uses: [
    ['RAG assistants & support bots', 'Answers must come from your documents. Hallucination = a wrong policy quoted to a customer. Groundedness checks are a core eval metric.'],
    ['Code generation', 'Invented APIs, flags and package names. Mitigate with compile/test loops and docs retrieval. (Fake package names are also a supply-chain risk.)'],
    ['Legal / medical / finance', 'High-stakes domains require citations, verification and a human in the loop; fabricated cases or dosages have already caused real incidents.'],
    ['Summarisation & extraction', 'Models can add details that were never in the source. Spot-check against the original and constrain outputs to quoted spans where possible.'],
  ],
  play: {
    title: 'See hallucination, then ground it',
    desc: 'Tab 1 (<b>illustrative</b> token probabilities): move the threshold to highlight low-confidence tokens in a fabricated vs a genuine citation. Tab 2 (<b>scripted</b> model answers): toggle whether the source is included and whether the model may abstain, then look at what happens to the three questions.',
    mount(el) {
      ui.tabs(el, [
        { id: 'heat', label: '1. Confidence heat-text', mount(p) {
          let which = 'fake', thr = 0.15; const view = h('div', { style: { lineHeight: '2.1', fontSize: '1.02rem' } }), st = h('div');
          const draw = () => {
            const data = which === 'fake' ? CITE_FAKE : CITE_REAL; view.innerHTML = ''; const lp = data.map(x => Math.log(x[1])); const low = data.filter(x => x[1] < thr).length;
            data.forEach(([t, pr]) => view.append(h('span', { title: 'p = ' + pr, style: { background: `color-mix(in srgb, var(--bad) ${Math.round((1 - pr) * 75)}%, transparent)`, borderBottom: pr < thr ? '3px solid var(--bad)' : '3px solid transparent', padding: '1px 0', whiteSpace: 'pre-wrap' } }, t)));
            st.innerHTML = ''; st.append(ui.stat('Mean log-prob', M.mean(lp).toFixed(2)), ui.stat('Lowest token prob', Math.min(...data.map(x => x[1])).toFixed(2)), ui.stat('Tokens < threshold', low + ' / ' + data.length));
          };
          p.append(row(ui.seg([['fake', 'Fabricated citation'], ['real', 'Genuine citation']], which, v => { which = v; draw(); })), ui.slider('Flag tokens with p below', { min: 0.02, max: 0.5, step: 0.01, value: 0.15, fmt: v => v.toFixed(2), onInput: v => { thr = v; draw(); } }), h('div', { class: 'card' }, view), st,
            h('div', { class: 'small muted' }, 'Illustrative per-token probabilities (hand-authored to mimic typical model behaviour; hover a token for its value). Takeaway: low confidence on <i>specifics</i> is a useful but imperfect warning sign, and a model can also be confidently wrong.')); draw();
        } },
        { id: 'ground', label: '2. Grounded vs ungrounded', mount(p) {
          let g = 0, a = 0; const res = h('div'), src = h('div', { class: 'callout' });
          const draw = () => {
            src.style.display = g ? '' : 'none'; res.innerHTML = ''; let bad = 0;
            GQ.forEach(q => { const [txt, kind] = q.a[g + ',' + a]; if (kind === 'bad') bad++; res.append(h('div', { class: 'crow' }, h('div', { class: 'ct' }, h('b', {}, 'Q: ' + q.q), h('div', {}, 'A: ' + txt)), h('span', { class: 'small ' + KIND[kind][1] }, KIND[kind][0]))); });
            res.append(ui.callout(`Hallucinated answers: <b>${bad} / 3</b>. ` + (bad === 0 ? 'Grounding plus permission to abstain removed them.' : (g && !a ? 'The source is present, but nothing forces the model to stay inside it: it still fills gaps from its own "knowledge".' : 'Without a source the model has nothing to base specifics on.')), bad === 0 ? 'good' : 'bad'));
          };
          src.innerHTML = '<b>Source passage in the prompt:</b> ' + esc(SRC);
          p.append(row(ui.toggle('Include the source passage (grounding)', false, v => { g = v ? 1 : 0; draw(); }), ui.toggle('Instruct: answer only from the source; otherwise say "not stated"', false, v => { a = v ? 1 : 0; draw(); })), src, res,
            h('div', { class: 'small muted' }, 'Scripted answers illustrating typical model behaviour in each configuration (not live model output).')); draw();
        } },
      ]);
    },
  },
  tasks: [{
    title: 'Fact-check against the source',
    desc: `<b>Source passage:</b> <i>"${esc(SRC)}"</i><br>Classify each statement a model produced as <b>Supported</b> (stated in the source), <b>Not in source</b> (cannot be verified from it) or <b>Contradicted</b> (the source says otherwise).`,
    mount(el, { complete }) {
      Task.classify(el, { cats: ['Supported', 'Not in source', 'Contradicted'], items: [
        ['"Nimbus-3 launched in March 2024."', 0, 'Stated directly.'],
        ['"The battery lasts about a week."', 2, 'The source says 14 days, which contradicts "about a week".'],
        ['"It supports Wi-Fi 6."', 1, 'Only Bluetooth 5.3 is mentioned: Wi-Fi is not in the source (an extrinsic hallucination).'],
        ['"Orbit Labs was founded in Lisbon."', 0, 'Stated directly.'],
        ['"The sensor is also sold in the US."', 2, 'The source says it is sold <i>only</i> in Europe.'],
        ['"It weighs 48 grams, lighter than most competing sensors."', 1, 'The weight is supported, but the comparison with competitors is not in the source. Half-true statements need splitting.'],
      ] }, complete);
    },
  }],
  quiz: [
    { q: 'Why do language models hallucinate?', o: ['They are trained to produce plausible continuations, and "I don\'t know" is rarely the most likely continuation', 'Their memory is full', 'Temperature is always too high', 'They deliberately lie'], a: 0, why: 'Next-token prediction yields fluent text even when the underlying fact is missing or weakly stored.' },
    { q: 'You add retrieved documents to the prompt. Is hallucination now impossible?', o: ['Yes, grounding eliminates it', 'No: the model can still ignore, misread or extend the sources, so you instruct abstention and evaluate groundedness', 'Only if temperature is 0', 'Only for short documents'], a: 1, why: 'Grounding reduces hallucination but doesn\'t remove it. In the playground the grounded model still invented a Wi-Fi claim until abstention was allowed.' },
    { q: 'Which is the strongest mitigation for a citation-heavy legal-research feature?', o: ['Lower the temperature', 'Retrieve real sources, make the model cite them, and programmatically verify each citation exists', 'Ask the model "are you sure?"', 'Use a bigger context window'], a: 1, why: 'Verify claims against ground truth. Asking the same model to self-assess is unreliable.' },
  ],
  recap: ['Hallucination = fluent output not supported by the source or the truth; it is the default failure mode of next-token prediction.', 'Specifics (names, numbers, dates, citations) are the risky parts; format and boilerplate are easy.', 'Ground the answer, allow "not stated", demand citations and verify them. Temperature alone does not fix it.', 'Judge answers against the source: Supported, Not in source or Contradicted.'],
};

/* =====================================================================
   7. REASONING MODELS  (illustrative Monte-Carlo model)
   ===================================================================== */
/* N-step task. Each step attempt is right w.p. s. With a verifier (cost +0.5 per attempt) a wrong attempt is caught w.p. v and retried up to `retries` times.
   A wrong chain gives one of W wrong answers (uniform). Majority vote over the first k chains. Returns accuracy and cost (in units of one plain chain) for k=1..kmax. */
function reasonSim(o) {
  const { N, s, verify, v, retries, W, trials, kmax } = o; const r = M.rng(2024);
  const acc = Array(kmax).fill(0), cost = Array(kmax).fill(0), ac = verify ? 1.5 : 1;
  for (let t = 0; t < trials; t++) {
    const cnt = Array(W + 1).fill(0); let cs = 0;
    for (let c = 0; c < kmax; c++) {
      let ok = true;
      for (let i = 0; i < N; i++) {
        let tries = 0;
        for (;;) { cs += ac; if (r() < s) break; if (verify && tries < retries && r() < v) { tries++; continue; } ok = false; break; }
      }
      cnt[ok ? 0 : 1 + Math.floor(r() * W)]++;
      const mx = Math.max(...cnt), tied = []; cnt.forEach((x, i) => { if (x === mx) tied.push(i); });
      if ((tied.length === 1 ? tied[0] : tied[Math.floor(r() * tied.length)]) === 0) acc[c]++;
      cost[c] += cs;
    }
  }
  return { acc: acc.map(x => x / trials), cost: cost.map(x => x / trials / N) };
}
const RT = { N: 8, s: 0.95, W: 3, v: 0.6, trials: 3000, budget: 5, target: 0.9 };

const L7 = {
  id: 'reasoning', title: 'Reasoning & "thinking" models', tagline: 'Trading extra inference compute for accuracy: chain-of-thought, verification and voting.', time: '25 min',
  learn: `<p>Standard LLMs answer in one pass of "fast thinking". <b>Reasoning models</b> (the "thinking" modes of current frontier models) first generate a long hidden or visible <b>chain of thought</b>: they break the problem into steps, try approaches, check intermediate results and backtrack, and only then answer. They are trained for this with reinforcement learning on problems that have <b>verifiable answers</b> (math, code that passes tests), so reasoning behaviours that lead to correct answers get reinforced. This is <b>test-time (inference-time) compute</b>: you buy accuracy with extra tokens.</p>
<p><b>Why more steps need help.</b> If each step is right with probability <code>s</code>, an <code>N</code>-step solution is right with <code>s^N</code>. Errors <i>compound</i>: even s = 0.95 gives only 66% over 8 steps. Three levers fight that:</p>
<ul><li><b>Verification / retry.</b> Check each step (unit test, calculator, a verifier model) and redo it if it fails. Cheap when the verifier is good, useless when it misses errors.</li>
<li><b>Self-consistency (majority vote).</b> Sample <code>k</code> independent chains and take the most common final answer. It works because wrong answers tend to <i>disagree</i> with each other while right ones agree, but only if errors are diverse. If every wrong chain lands on the same wrong answer, voting can't help.</li>
<li><b>Better base accuracy per step</b> (a stronger model).</li></ul>
<p><b>Costs.</b> Cost and latency scale with total tokens: <code>k &times; steps &times; (1 + verification overhead)</code>. Reasoning tokens are billed as output tokens. Use thinking for maths, coding, planning and multi-constraint problems; <i>don't</i> pay for it on simple extraction or chat. Most APIs expose a <b>thinking budget</b> or <b>effort</b> parameter. The playground is a deliberately simple <b>illustrative model</b> (a Monte-Carlo simulation of the arithmetic above), not a real LLM.</p>`,
  example: `<p>An 8-step problem, per-step accuracy 0.95:</p>
<pre>single chain:            0.95^8  = 66.3%   (cost 1x)
step accuracy 0.99:      0.99^8  = 92.3%   (a better model)
20 steps at 0.95:        0.95^20 = 35.8%   (longer tasks collapse)</pre>
<p>Now add <b>self-consistency</b> with k = 5 chains. If a wrong chain ends in one of 3 equally likely wrong answers, the correct answer (66% per chain) usually forms the plurality, giving roughly <b>88%</b> accuracy at <b>5&times;</b> cost. Add a verifier that catches 60% of bad steps and retries once, and a single chain jumps to ~84% at ~1.5&times; cost, and k = 3 chains reach ~95% for ~4.6&times;. Verification is the cheaper lever per point of accuracy, and the two compose.</p>`,
  uses: [
    ['Coding agents', 'Run the tests after each edit (a perfect verifier) and retry. This is why code is the best use case for reasoning-style loops.'],
    ['Math, science and planning tasks', 'Multi-step problems where one slip ruins the answer: use thinking models and, for critical answers, majority voting.'],
    ['Cost routing', 'Send easy requests to a fast model and hard ones to a thinking model with a token budget (Module 6 routing lesson).'],
    ['Evaluations', 'Many benchmarks report "pass@k" or "majority@k". Know which one a leaderboard number is before comparing it with your single-sample experience.'],
  ],
  play: {
    title: 'Accuracy vs cost for multi-step reasoning (illustrative model)',
    desc: 'Monte-Carlo simulation (3000 seeded trials, up to 15 chains per trial). Try: (1) <code>distinct wrong answers</code> = 1: voting stops helping because wrong chains agree. (2) Raise <code>steps</code> to 20 and watch single-chain accuracy collapse. (3) Verification on with a catch rate of 0.9. (4) Read cost off the lower chart: it is proportional to tokens generated.',
    mount(el) {
      const st = { N: 8, s: 0.95, verify: true, v: 0.6, retries: 1, W: 3, k: 3 };
      const c = ui.canvas(el, 320); const stats = h('div');
      const sl = (l, k, min, max, step, fmt) => ui.slider(l, { min, max, step, value: st[k], fmt, onInput: x => { st[k] = x; draw(); } });
      function draw() {
        const base = { N: st.N, s: st.s, W: st.W, trials: 3000, kmax: 15 };
        const a = reasonSim(Object.assign({ verify: st.verify, v: st.v, retries: st.retries }, base)), b = reasonSim(Object.assign({ verify: false, v: 0, retries: 0 }, base));
        const g = c.g, T = ui.theme(); g.clearRect(0, 0, c.w, c.h); const ks = Array.from({ length: 15 }, (_, i) => i + 1);
        const mk = (arr, col, dash) => ({ pts: ks.map((k, i) => [k, arr[i]]), color: col, dash });
        const pa = ui.plot(g, { x: 0, y: 0, w: c.w, h: 160, xmin: 1, xmax: 15, ymin: 0, ymax: 1, xticks: 14, yticks: 4, ylabel: 'accuracy', series: [mk(b.acc, T.muted, [5, 4]), mk(a.acc, T.accent)], dots: [{ x: st.k, y: a.acc[st.k - 1], color: T.accent, r: 6 }] });
        const cmax = Math.max(1, ...a.cost, ...b.cost) * 1.05;
        ui.plot(g, { x: 0, y: 160, w: c.w, h: 160, xmin: 1, xmax: 15, ymin: 0, ymax: cmax, xticks: 14, yticks: 4, xlabel: 'k = number of sampled chains (majority vote)', ylabel: 'cost (×)', series: [mk(b.cost, T.muted, [5, 4]), mk(a.cost, T.warn)], dots: [{ x: st.k, y: a.cost[st.k - 1], color: T.warn, r: 6 }] });
        stats.innerHTML = ''; stats.append(ui.stat('Accuracy at chosen k', M.pct(a.acc[st.k - 1], 1)), ui.stat('Cost at chosen k', a.cost[st.k - 1].toFixed(1) + '×'), ui.stat('Single chain, no verifier', M.pct(Math.pow(st.s, st.N), 1)), ui.stat('Plain voting at same k', M.pct(b.acc[st.k - 1], 1) + ' / ' + b.cost[st.k - 1].toFixed(0) + '×'));
      }
      c.redraw = draw;
      el.prepend(sl('Steps in the problem (N)', 'N', 1, 20, 1), sl('Per-step accuracy (s)', 's', 0.5, 0.99, 0.01, v => v.toFixed(2)), sl('Distinct wrong answers', 'W', 1, 8, 1));
      el.append(row(ui.toggle('Verifier on (+50% cost per attempt)', true, v => { st.verify = v; draw(); })), sl('Verifier catch rate', 'v', 0, 1, 0.05, v => v.toFixed(2)), sl('Max retries per step', 'retries', 0, 3, 1),
        sl('Chains sampled (k)', 'k', 1, 15, 1), stats, h('div', { class: 'small muted' }, 'Solid = your configuration, dashed = plain voting without verifier. Illustrative model: independent errors, wrong answers spread uniformly over the "distinct wrong answers".'));
      draw();
    },
  },
  tasks: [{
    title: 'Reach 90% on an 8-step problem within 5× cost',
    desc: 'Problem: <b>8 steps</b>, per-step accuracy <b>0.95</b>, wrong chains end in one of 3 wrong answers, and you have a (weak) verifier that catches <b>60%</b> of bad steps. Choose settings so that simulated accuracy is <b>&ge; 90%</b> with total cost <b>&le; 5&times;</b> a single plain chain. Voting alone will not get there.',
    hint: 'Neither lever is enough alone within budget: a verifier with retries makes each chain better (about 1.5× cost per chain), then a few votes (k = 3) finish the job.',
    mount(el, { complete }) {
      const st = { verify: false, retries: 0, k: 1 }; const fb = h('div'); let res = null;
      const run = () => {
        res = reasonSim({ N: RT.N, s: RT.s, W: RT.W, v: RT.v, trials: RT.trials, kmax: 9, verify: st.verify, retries: st.retries });
        const a = res.acc[st.k - 1], cst = res.cost[st.k - 1], ok = a >= RT.target && cst <= RT.budget;
        fb.innerHTML = ''; fb.append(row(ui.stat('Accuracy', M.pct(a, 1) + ' (goal ≥ 90%)'), ui.stat('Cost', cst.toFixed(1) + '× (limit ≤ 5×)')),
          ui.callout(ok ? '<b>Solved.</b> Verification improved each chain cheaply, and a few votes removed the remaining random errors.' : (a >= RT.target ? 'Accurate enough but too expensive. Find a cheaper combination.' : (cst > RT.budget ? 'Over budget.' : 'Not accurate enough yet.')), ok ? 'good' : 'warn'));
        if (ok) complete();
      };
      el.append(row(ui.toggle('Verifier on (+50% cost per attempt)', false, v => { st.verify = v; run(); })), ui.slider('Max retries per step', { min: 0, max: 3, step: 1, value: 0, onInput: v => { st.retries = v; run(); } }),
        ui.slider('Chains sampled (k)', { min: 1, max: 9, step: 1, value: 1, onInput: v => { st.k = v; run(); } }), fb); run();
    },
  }],
  quiz: [
    { q: 'What is "test-time compute" in the context of reasoning models?', o: ['Compute used for unit tests', 'Spending extra tokens at inference (long chains of thought, sampling, verification) to improve answers', 'Training the model on test sets', 'Running the model on a faster GPU'], a: 1, why: 'Reasoning models trade more generated tokens (cost and latency) for higher accuracy on hard problems.' },
    { q: 'Majority voting over k chains works best when:', o: ['All wrong chains give the same wrong answer', 'Wrong answers are diverse (errors are independent) while right chains agree', 'k = 2', 'The temperature is 0'], a: 1, why: 'Voting needs correct answers to out-vote scattered wrong ones. At temperature 0 all chains are identical, and correlated errors vote together.' },
    { q: 'A 10-step pipeline has 98% accuracy per step. Roughly what is end-to-end accuracy?', o: ['98%', '90%', '82%', '50%'], a: 2, why: '0.98<sup>10</sup> &asymp; 0.817. Errors compound multiplicatively, so long agentic workflows need verification at each step.' },
  ],
  recap: ['Reasoning models spend extra inference tokens on chains of thought, trained with RL on verifiable rewards.', 'Per-step errors compound: s^N. Long tasks collapse without checks.', 'Verification/retry and majority voting both raise accuracy; they compose, but each costs tokens and voting needs diverse errors.', 'Pay for thinking only where it helps: hard multi-step problems, not simple extraction.'],
};

LML.addModule({ id: 'llms', num: 3, icon: '🤖', title: 'How LLMs work', blurb: 'Pre-training, tuning, sampling, context and why models hallucinate.', lessons: [L1, L2, L3, L4, L5, L6, L7] });
})();
