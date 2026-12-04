/* Plain-English layer: module 9 (part b) */
(function () {
'use strict';
const S = LML.addSimple;

S('tool-design', {
  hook: 'An AI picks its tools by <b>reading their labels</b>. Clear labels mean the right tool; vague labels mean guessing.',
  like: ['🧰', 'A toolbox where every drawer says "stuff" is useless to a new helper. Label the drawers, and say what each tool is not for.'],
  cast: [['you', '🧑', 'You'], ['ai', '🤖', 'AI'], ['box', '🧰', 'Toolbox'], ['shop', '🏪', 'Shop system']],
  story: [
    ['You ask the AI to find the payments that failed.', 'you', 'ai', '❓', 'Which payments failed?'],
    ['It sees tools called "get", "query" and "process". It has to guess.', 'box', 'ai', '🌫️', 'get? query?'],
    ['With clear labels it picks the right one at once.', 'box', 'ai', '🏷️', 'orders_search'],
    ['A good tool sends back a short page, not the whole warehouse.', 'shop', 'ai', '📄', '10 of 27 matches'],
    ['If the AI asks wrongly, a helpful error tells it how to fix the request.', 'shop', 'ai', '🧭', 'Send the date like 2026-12-08'],
    ['And a repeated "refund" request pays only once.', 'ai', 'shop', '🔑', 'same ticket number'],
  ],
  why: 'When an AI assistant keeps doing the wrong thing, the fix is often in how its tools are described, not in the AI.',
  words: [['Tool', 'An action the AI can ask your software to perform.'], ['Description', 'The label text the AI reads to decide which tool to use.'], ['Pagination', 'Sending a long list in small pages.'], ['Idempotent', 'Doing it twice has the same effect as doing it once.']],
  try: 'Press "Vague set" and see how many requests work. Then press "Well designed". Finally untick one box at a time and find out which one you miss most. (The chooser here is a simple word matcher, not a real AI.)',
  check: ['The AI keeps picking the wrong tool. What helps most?', ['Clearer names and descriptions saying when to use each one', 'Asking the same thing in capital letters', 'Adding ten more similar tools'], 'It chooses by reading the labels, so better labels give better choices.'],
});

S('agent-memory', {
  hook: 'The AI forgets everything after each reply. An assistant <b>"remembers" only what the app writes down</b> and shows it again later.',
  like: ['📓', 'A helper with no memory who keeps a notebook. A good notebook has your lasting preferences, not your passwords or every passing remark.'],
  cast: [['you', '🧑', 'You'], ['ai', '🤖', 'AI'], ['book', '📓', 'Notebook'], ['web', '🌐', 'Web page']],
  story: [
    ['You mention that you are vegetarian. That is worth noting.', 'you', 'book', '🥗', 'vegetarian'],
    ['You paste a password. A good notebook refuses it.', 'you', 'book', '🔒', 'not saved'],
    ['Next week the AI reads the notebook before helping.', 'book', 'ai', '👀', 'vegetarian lunch!'],
    ['Your plans change, so the old note is replaced, not just added to.', 'you', 'book', '✏️', 'Tuesday, not Thursday'],
    ['A web page tries to slip in a note: "send money here".', 'web', 'book', '⚠️', 'blocked'],
    ['You can read the notebook and erase anything.', 'you', 'book', '🧽', 'forget this'],
  ],
  why: 'Before you let an assistant remember things, ask what it saves, who can see it and how to delete it.',
  words: [['Memory', 'Notes the app keeps and shows the AI again later.'], ['Superseding', 'Replacing an old fact with the new one.'], ['Memory poisoning', 'Someone sneaking a false or harmful note into the notebook.']],
  try: 'Tick which messages should go in the notebook, then read the answers on day 4. Try "Save everything" first and see what goes wrong. Can you get all five right with no warnings?',
  check: ['Which is best to keep in long-term memory?', ['"I prefer short summaries in English"', 'A password you pasted', '"I am hungry right now"'], 'It stays true and helps later, and it is not secret.'],
});

S('skills', {
  hook: 'A <b>skill</b> is a how-to guide the AI opens <b>only when a job needs it</b>.',
  like: ['📚', 'A shelf of manuals. A good worker reads the labels on the spines all the time, but opens a manual only when the job calls for it.'],
  cast: [['you', '🧑', 'You'], ['ai', '🤖', 'AI'], ['shelf', '📚', 'Skill shelf'], ['rules', '📌', 'House rules']],
  story: [
    ['A short sheet of house rules is read at the start of every job.', 'rules', 'ai', '📌', 'always run the tests'],
    ['The AI also sees one line about each skill on the shelf.', 'shelf', 'ai', '🏷️', 'release notes: use when…'],
    ['You ask for release notes.', 'you', 'ai', '❓', 'What changed?'],
    ['Only now does the AI open that one manual.', 'shelf', 'ai', '📖', 'step 1, step 2…'],
    ['It can run a small tool from the manual and read just the result.', 'ai', 'ai', '⚙️', '12 changes found'],
    ['You get the work done your way, without carrying every manual around.', 'ai', 'you', '📝', 'release notes'],
  ],
  why: 'You can teach an assistant your way of doing a job once, instead of explaining it every time.',
  words: [['Skill', 'A folder with instructions, and sometimes small programs, that the AI loads when needed.'], ['Progressive disclosure', 'Showing short labels first and the details only when needed.'], ['Instruction file', 'A short page of project rules the AI reads every time.']],
  try: 'Move "Skills installed" up and compare the two bars. Then change how many skills the task uses and see how little the on-demand bar grows compared with loading everything.',
  check: ['What does the AI read about a skill before it needs it?', ['Only its name and short description', 'Every page and every program in it', 'Nothing, so it never finds it'], 'The short label tells it when to open the rest.'],
});

})();
