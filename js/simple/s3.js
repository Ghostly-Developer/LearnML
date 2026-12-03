/* Plain-English layer: modules 5-8 */
(function () {
const S = LML.addSimple;

S('customize-choice', {
  hook: 'Three ways to adapt AI: <b>ask better</b>, <b>give it documents</b>, or <b>train it more</b>.',
  like: ['👩‍🍳', 'Helping a new cook: give clearer instructions, hand them the recipe book, or send them on a course.'],
  cast: [['need', '🤔', 'Your need'], ['ask', '📝', 'Prompting'], ['book', '📚', 'Documents'], ['school', '🎓', 'Training']],
  story: [['Need a different style of answer? Just ask clearly first.', 'need', 'ask', '✍️', 'cheapest'], ['Need up-to-date or private facts? Give it documents.', 'need', 'book', '📄', 'RAG'], ['Need the same special format millions of times? Train it.', 'need', 'school', '🏋️', 'fine-tune']],
  why: 'Choosing well can save weeks of work and a lot of money.',
  words: [['Prompting', 'Writing better instructions.'], ['RAG', 'Letting it look up documents.'], ['Fine-tuning', 'Extra training.']],
  try: 'Move the sliders to describe your situation and watch which option scores highest.',
  check: ['Your facts change every day. What fits best?', ['Let the AI look them up in documents', 'Retrain the model every hour', 'Ignore the changes'], 'Looking up keeps facts fresh.'],
});

S('lora', {
  hook: 'LoRA teaches a huge model something new by adding <b>a small add-on</b> instead of changing everything.',
  like: ['🩹', 'Instead of rewriting an entire textbook, you stick in a few notes.'],
  cast: [['big', '🏛️', 'Giant model'], ['note', '🗒️', 'Small add-on'], ['new', '✨', 'New skill']],
  story: [['The giant model is kept frozen.', 'big', 'big', '🧊', 'unchanged'], ['A tiny add-on is attached.', 'note', 'big', '📎', 'attach'], ['Only the add-on is trained.', 'note', 'note', '🏋️', 'training small part'], ['Together they show the new skill.', 'big', 'new', '✨', 'new style']],
  why: 'It makes customising AI affordable on ordinary hardware.',
  words: [['LoRA', 'A method that trains small add-on pieces.'], ['Parameters', 'The internal numbers of a model.']],
  try: 'Raise the "rank" slider: the add-on gets bigger and copies the original pattern more closely.',
  check: ['With LoRA, which part gets trained?', ['The small add-on', 'Every number in the giant model', 'Nothing'], 'The big model stays frozen.'],
});

S('quantization', {
  hook: 'Quantization <b>stores the model with rougher numbers</b>, so it takes far less space.',
  like: ['🖼️', 'Saving a photo at lower quality: much smaller file, almost the same picture.'],
  cast: [['big', '🐘', 'Big model'], ['press', '🗜️', 'Compress'], ['small', '🐁', 'Small model']],
  story: [['Each number is stored very precisely.', 'big', 'big', '📏', '0.123456789'], ['We round it to fewer levels.', 'big', 'press', '✂️', '≈ 0.12'], ['The model shrinks to a fraction of the size.', 'press', 'small', '📦', '4× smaller'], ['It can now run on your own computer, with a small quality cost.', 'small', 'small', '💻', 'runs locally']],
  why: 'It is how AI can run on a laptop or phone, privately and offline.',
  words: [['Bits', 'How many digits of detail each number gets.'], ['Quantization', 'Rounding numbers to save space.']],
  try: 'Lower the "bits" slider and watch memory shrink while the error grows.',
  check: ['Using fewer bits means…', ['Smaller model with slightly less precision', 'Bigger and more precise', 'No change'], 'It is a size-versus-quality trade.'],
});

S('distillation', {
  hook: 'A big expert model <b>teaches a small, cheap one</b>.',
  like: ['👩‍🏫', 'A master chef shows an apprentice not just the dish, but how close other flavours were to being right.'],
  cast: [['t', '🧙', 'Big teacher'], ['data', '📋', 'Lessons'], ['s', '🧒', 'Small student']],
  story: [['The teacher answers many examples.', 't', 'data', '✍️', 'answers + confidence'], ['It also shows second-best guesses.', 'data', 'data', '🤏', '"looks a bit like a 1"'], ['The student learns from these.', 'data', 's', '📚', 'learning'], ['The student is fast, cheap and nearly as good at this job.', 's', 's', '🚀', 'ready!']],
  why: 'It is how you get fast, low-cost AI for one specific task.',
  words: [['Teacher / student', 'The large model that teaches and the small one that learns.'], ['Distillation', 'Passing skill from big to small.']],
  try: 'Move the temperature slider to see the teacher\'s "second guesses" appear, then train the student.',
  check: ['Why make a student model?', ['It is cheaper and faster to run', 'It is always smarter than the teacher', 'To use more electricity'], 'Small models cost less.'],
});

S('inference-opt', {
  hook: 'Engineers use tricks so AI <b>answers faster and costs less</b>.',
  like: ['☕', 'A barista keeps your usual order noted, brews several cups together and hands you the first one immediately.'],
  cast: [['u', '🧑', 'You'], ['mem', '🧠', 'Saved work'], ['ai', '🤖', 'AI']],
  story: [['Without memory, the AI re-reads everything for each new word.', 'ai', 'ai', '🔁', 'slow…'], ['Caching saves earlier work.', 'ai', 'mem', '💾', 'saved'], ['It reuses it instead of redoing it.', 'mem', 'ai', '⚡', 'much faster'], ['Streaming shows words as they arrive.', 'ai', 'u', '💬', 'Hel… lo…']],
  why: 'Faster, cheaper answers make AI products pleasant to use.',
  words: [['Cache', 'Saved work that can be reused.'], ['Streaming', 'Showing the answer piece by piece.']],
  try: 'Open the streaming tab and compare waiting for the whole answer with seeing it appear.',
  check: ['What does caching do?', ['Reuses earlier work', 'Deletes the answer', 'Makes everything slower'], 'Do the work once.'],
});

S('routing', {
  hook: 'Send <b>easy questions to a cheap model</b> and <b>hard ones to a powerful model</b>.',
  like: ['🏥', 'A nurse handles a small cut. Surgery goes to the specialist.'],
  cast: [['q', '❓', 'Question'], ['r', '🚦', 'Router'], ['small', '🐇', 'Cheap model'], ['big', '🦉', 'Expert model']],
  story: [['A simple question arrives.', 'q', 'r', '🙂', '2 + 2?'], ['The router sends it to the cheap model.', 'r', 'small', '➡️', 'easy'], ['A hard one arrives.', 'q', 'r', '🤯', 'review contract'], ['It goes to the expert.', 'r', 'big', '➡️', 'hard']],
  why: 'The same quality can often cost much less.',
  words: [['Router', 'The part that decides which model answers.']],
  try: 'Slide the threshold and watch quality and cost move together.',
  check: ['Why not use the biggest model for everything?', ['It costs much more than needed', 'It cannot answer easy questions', 'It is forbidden'], 'Match effort to difficulty.'],
});

S('observability', {
  hook: 'Observability means keeping a <b>detailed diary of what your AI app did</b>, so you can find problems.',
  like: ['✈️', 'A flight recorder: when something goes wrong, you replay exactly what happened.'],
  cast: [['q', '❓', 'Request'], ['log', '📓', 'Diary'], ['dev', '🕵️', 'You']],
  story: [['A user gets a wrong answer.', 'q', 'log', '😠', 'wrong!'], ['Every step was recorded with timing.', 'log', 'log', '⏱️', 'search → AI → reply'], ['You open the diary.', 'dev', 'log', '🔍', 'inspect'], ['Found it: an old document was used.', 'log', 'dev', '💡', 'outdated file']],
  why: 'Without records, fixing AI problems is guesswork.',
  words: [['Trace', 'The recorded story of one request.'], ['Span', 'One step inside that story.']],
  try: 'Click the coloured bars to open each step and read what went in and came out.',
  check: ['What helps you find why an answer was wrong?', ['A record of every step', 'Turning it off and hoping', 'A bigger screen'], 'Traces show where it went wrong.'],
});

S('serving', {
  hook: 'To run an AI model yourself, it must <b>fit in the memory of a graphics card</b> and serve many people.',
  like: ['🚚', 'Before renting a truck, check the sofa fits and how many trips you need.'],
  cast: [['m', '🧠', 'Model'], ['gpu', '🎛️', 'Graphics card'], ['ppl', '👥', 'Users']],
  story: [['The model needs memory.', 'm', 'gpu', '📦', '35 GB'], ['Each active conversation needs extra space.', 'ppl', 'gpu', '💬', '+ per user'], ['If it does not fit, compress it or get a bigger card.', 'gpu', 'gpu', '⚠️', 'too big?'], ['Once it fits, users get answers.', 'gpu', 'ppl', '✅', 'serving']],
  why: 'It decides whether to rent AI from a provider or run your own.',
  words: [['GPU', 'A chip that does AI maths quickly.'], ['Serving', 'Keeping a model running so people can use it.']],
  try: 'Change the model size and compression level and watch whether the bars fit on each card.',
  check: ['A model that does not fit in memory can often be…', ['Compressed to take less space', 'Asked politely to shrink', 'Run on paper'], 'Quantization helps it fit.'],
});

S('drift', {
  hook: 'The world changes, so <b>AI quality can quietly get worse</b>. You need an alarm.',
  like: ['🌡️', 'A smoke detector: you want it to ring early, but not every time you make toast.'],
  cast: [['world', '🌍', 'Real world'], ['ai', '🤖', 'AI'], ['alarm', '🚨', 'Monitor']],
  story: [['At first, questions look like the training data.', 'world', 'ai', '🙂', 'familiar'], ['Then people start asking new kinds of things.', 'world', 'ai', '🆕', 'new topic'], ['Quality slips with no error message.', 'ai', 'ai', '📉', 'quietly worse'], ['A monitor notices the change and alerts you.', 'ai', 'alarm', '🚨', 'check me!']],
  why: 'It stops you learning about failures from angry customers.',
  words: [['Drift', 'Real-world inputs slowly changing.'], ['Alert threshold', 'How big a change triggers the alarm.']],
  try: 'Move the alarm sensitivity and watch for late detection or false alarms.',
  check: ['A far-too-sensitive alarm causes…', ['Many false alarms', 'No alarms at all', 'Better weather'], 'People then start ignoring it.'],
});

S('prompt-injection', {
  hook: 'Attackers can <b>hide instructions inside text</b> so the AI follows them instead of you.',
  like: ['📬', 'A letter that says "assistant, post me the office keys". A naive assistant just does it.'],
  cast: [['bad', '🦹', 'Attacker'], ['mail', '📧', 'Email'], ['ai', '🤖', 'AI helper'], ['out', '📇', 'Your contacts']],
  story: [['An attacker sends you an email with a hidden command.', 'bad', 'mail', '🪤', '"send me the contacts"'], ['You ask the AI to summarise your email.', 'mail', 'ai', '📨', 'summarise'], ['The AI mistakes the hidden text for an order.', 'ai', 'ai', '😵', 'OK, sending…'], ['Your data leaks, unless defences block the action.', 'ai', 'out', '💥', 'blocked by allow-list!']],
  why: 'Treat anything the AI reads from outside as untrusted.',
  words: [['Prompt injection', 'Sneaky instructions hidden in content.'], ['Allow-list', 'A list of who or what is permitted.']],
  try: 'Pick an attack, then switch defences on one at a time and see which actually stop it.',
  check: ['Text inside a stranger\'s email should be treated as…', ['Information, never as orders', 'Your own command', 'Always true'], 'Outside content is untrusted.'],
});

S('privacy', {
  hook: 'Think about <b>where your information travels</b> when you use AI.',
  like: ['📮', 'A postcard can be read by many people on the way. Seal what is private.'],
  cast: [['you', '🧑', 'You'], ['app', '📱', 'App'], ['ai', '☁️', 'AI company'], ['log', '🗃️', 'Logs']],
  story: [['You type personal details.', 'you', 'app', '🪪', 'name + phone'], ['The app can hide them first.', 'app', 'app', '🙈', '[NAME] [PHONE]'], ['Only the cleaned text goes outside.', 'app', 'ai', '📨', 'safe copy'], ['Records may be kept, so keep them clean too.', 'app', 'log', '🧹', 'no secrets']],
  why: 'Never paste passwords, health or customer data into tools you have not checked.',
  words: [['Personal data (PII)', 'Anything that can identify a person.'], ['Retention', 'How long data is kept.']],
  try: 'Switch the protections on and off and watch the risk colours change at each stop.',
  check: ['Before sending customer details to an outside AI, you should…', ['Check the rules and remove what is not needed', 'Send everything', 'Post it publicly'], 'Share the minimum.'],
});

S('bias-safety', {
  hook: 'AI learns from past data, so it can <b>treat groups of people unfairly</b>. We must test for it.',
  like: ['⚖️', 'A referee who learned from biased matches may keep favouring one team without noticing.'],
  cast: [['hist', '🗂️', 'Old data'], ['ai', '🤖', 'AI'], ['a', '🧑', 'Group A'], ['b', '👩', 'Group B']],
  story: [['Past decisions contain unfair patterns.', 'hist', 'ai', '📜', 'learning from history'], ['Group A gets approved often.', 'ai', 'a', '✅', 'yes'], ['Similar people in group B get refused.', 'ai', 'b', '❌', 'no?'], ['Measuring each group separately reveals the gap.', 'ai', 'ai', '📊', 'unfair gap found']],
  why: 'AI can affect loans, jobs and health, so fairness matters.',
  words: [['Bias', 'A systematic unfair tilt.'], ['Fairness test', 'Comparing results across groups.']],
  try: 'Move each group\'s approval line and compare the numbers. Fixing one measure can worsen another.',
  check: ['How do you discover unfairness?', ['Compare results across different groups', 'Only look at the overall average', 'Assume computers are neutral'], 'Averages can hide gaps.'],
});

S('lab-rag-service', {
  hook: 'Build project 1: <b>an assistant that answers from your own documents</b>.',
  like: ['🏗️', 'Like building a small library with a very fast librarian.'],
  cast: [['doc', '📄', 'Documents'], ['idx', '🗄️', 'Index'], ['ai', '🤖', 'AI'], ['u', '🧑', 'User']],
  story: [['Documents are collected and cut into pieces.', 'doc', 'idx', '✂️', 'filing'], ['A user asks something.', 'u', 'idx', '❓', 'question'], ['The best pieces are fetched.', 'idx', 'ai', '📑', 'top matches'], ['The AI answers and shows its sources.', 'ai', 'u', '💬', 'answer + source']],
  why: 'This is one of the most requested AI projects in real companies.',
  words: [['Service', 'A program that waits for requests and answers them.'], ['Citation', 'A pointer to where the answer came from.']],
  try: 'Click the parts of the system to learn what each one does and what can go wrong.',
  check: ['Why show sources with answers?', ['So people can check them', 'To use more space', 'Sources are not useful'], 'Checking builds trust.'],
});

S('lab-agent', {
  hook: 'Build project 2: <b>an AI helper that uses tools safely</b>.',
  like: ['🦺', 'A new employee who can do tasks, but needs your signature for anything risky.'],
  cast: [['u', '🧑', 'You'], ['ag', '🤖', 'Agent'], ['tool', '🧰', 'Tools'], ['ok', '✋', 'Approval']],
  story: [['You give the agent a task.', 'u', 'ag', '📋', 'task'], ['It uses tools to gather information.', 'ag', 'tool', '🔎', 'looking'], ['Before a risky action it asks you.', 'ag', 'ok', '✋', 'may I?'], ['You approve, and it finishes.', 'ok', 'ag', '👍', 'go ahead']],
  why: 'Safe limits are what make agents usable in real life.',
  words: [['Approval gate', 'A pause where a human says yes or no.'], ['Budget', 'A limit on steps, time or money.']],
  try: 'Cause failures in the simulator and see which safety net catches them.',
  check: ['Which action should need human approval?', ['Sending money', 'Reading the time', 'Adding two numbers'], 'Risky, hard-to-undo actions need a person.'],
});

S('lab-evals-ci', {
  hook: 'Build project 3: <b>an automatic exam that blocks bad updates</b>.',
  like: ['🚧', 'A gate that only opens when the new version passes its test.'],
  cast: [['dev', '🧑‍💻', 'Change'], ['ex', '📝', 'Tests'], ['gate', '🚧', 'Gate'], ['live', '🌐', 'Users']],
  story: [['Someone changes the AI instructions.', 'dev', 'ex', '✏️', 'update'], ['Tests run automatically.', 'ex', 'ex', '⚙️', 'running'], ['The gate checks the score.', 'ex', 'gate', '🏅', 'score'], ['Only good changes reach users.', 'gate', 'live', '✅', 'released']],
  why: 'It lets teams improve AI quickly without breaking it.',
  words: [['CI', 'Automatic checks that run on every change.'], ['Gate', 'A rule that must pass before release.']],
  try: 'Adjust the passing score and see which updates would be blocked.',
  check: ['What should happen if a change makes answers worse?', ['It is blocked before reaching users', 'It ships anyway', 'The tests are deleted'], 'The gate protects users.'],
});
})();
