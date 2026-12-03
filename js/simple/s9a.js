/* Plain-English layer: module 9 part A (harness, context-engineering) */
(function () {
const S = LML.addSimple;

S('harness', {
  hook: 'An AI model on its own only writes text. The <b>harness</b> is the program around it that lets it do things safely: it runs the tools, keeps it on track and stops it when needed.',
  like: ['🚗', 'The model is the engine. The harness is the rest of the car: steering, brakes, dashboard and seat belts. A great engine with no brakes is not a great car.'],
  cast: [['you', '🧑', 'You'], ['h', '🧰', 'Harness'], ['ai', '🤖', 'AI model'], ['tools', '🛠️', 'Tools']],
  story: [
    ['You give the agent a job.', 'you', 'h', '📋', 'Fix the failing test'],
    ['The harness asks the AI what to do first.', 'h', 'ai', '❓', 'What next?'],
    ['The AI suggests an action. It cannot act by itself.', 'ai', 'h', '💡', 'Run the tests'],
    ['The harness runs the tool and brings back the result.', 'h', 'tools', '▶️', 'run_tests'],
    ['The AI suggests deleting files. The harness says "not without asking".', 'ai', 'h', '🛑', 'Blocked: ask a human'],
    ['The AI says it is done. The harness checks before believing it.', 'h', 'tools', '✅', 'Tests pass?'],
    ['Only then does the harness report back to you.', 'h', 'you', '📨', 'Done, and checked'],
  ],
  why: 'Two apps can use the same AI model and behave very differently. Usually the difference is the harness.',
  words: [['Harness', 'The program around an AI model that runs its tools, sets limits and keeps records.'], ['Agent', 'The AI model plus its harness and tools, working on a task step by step.'], ['Step limit', 'A maximum number of turns, so a stuck agent cannot run forever.'], ['Permission gate', 'A check that stops risky actions unless a person approves them.'], ['Verification', 'The harness checking the result itself instead of trusting "I\'m done".']],
  try: 'Pick a scenario and switch the parts of the harness on and off. Watch the same AI succeed, give up, claim a fake success, or delete files it should not touch.',
  check: ['A company switches to a smarter AI model but keeps a harness with no limits and no checks. What is still missing?', ['Limits, safety checks and verification around the model', 'A faster internet connection', 'Nothing: a smarter model fixes everything'], 'The model suggests actions; the harness keeps them safe, bounded and checked.'],
});

S('context-engineering', {
  hook: 'On every step an AI agent rereads a <b>small desk</b> of notes. Context engineering is choosing what goes on that desk: what to keep, what to shorten, and what to leave on the shelf until it is needed.',
  like: ['🗂️', 'A chef\'s workstation: today\'s orders and the knife are on the counter, the cookbook stays on the shelf until a recipe is needed, and yesterday\'s scraps go in the bin so nobody cooks with them by mistake.'],
  cast: [['ai', '🤖', 'AI agent'], ['desk', '🗒️', 'Its desk'], ['shelf', '📚', 'Shelf'], ['bin', '🗑️', 'Bin']],
  story: [
    ['The agent works for an hour. Its desk fills with long logs and copies of files.', 'ai', 'desk', '📄', 'So much paper…'],
    ['A huge manual is swapped for a sticky note saying where it is.', 'desk', 'shelf', '📌', 'See shelf, page 12'],
    ['Old test results that are now wrong go in the bin, so they cannot mislead.', 'desk', 'bin', '❌', 'Outdated'],
    ['The user\'s important rule is kept as a short note.', 'ai', 'desk', '📝', 'Never touch the old invoices'],
    ['When a detail is needed, the agent fetches just that page.', 'shelf', 'ai', '📖', 'Amounts are in cents'],
    ['A tidy desk is cheaper and the agent makes fewer mistakes.', 'ai', 'ai', '✅', 'Right answer'],
  ],
  why: 'AI tools charge for everything the model rereads on every step, and a cluttered or outdated desk leads to wrong answers. Good context is both cheaper and more accurate.',
  words: [['Context', 'Everything the AI can see when it decides its next step.'], ['Summary', 'A short version of earlier work. Handy, but it can lose exact details.'], ['Fetch later', 'Keep a note of where something is and read it only when needed.'], ['Stale', 'Information that was true earlier but is out of date now.'], ['Prompt caching', 'A discount for repeating the same opening text on every request, so stable things go first.']],
  try: 'Each row is something on the agent\'s desk. Choose keep, shorten, fetch later or drop for each, and watch the bar shrink. The table at the bottom shows which questions the agent can still answer.',
  check: ['The agent read a file, then changed that file. What should stay on its desk?', ['A note saying where the file is, so it can read the new version', 'The old copy it read first', 'Nothing, and hope it remembers'], 'The old copy is out of date and could mislead it. Reading the current version when needed is safer.'],
});
})();
