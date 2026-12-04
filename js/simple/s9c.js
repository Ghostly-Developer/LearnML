/* Plain-English layer: module 9 (multi-agent patterns, verification of long-running agents) */
(function () {
const S = LML.addSimple;

S('multi-agent', {
  hook: 'Instead of one AI doing everything, a <b>lead AI splits a big job, hands the parts to helper AIs</b>, and combines what they send back.',
  like: ['🍳', 'A head chef gives each cook one dish. The kitchen gets faster, but all the cooks share one stove, and with too many cooks they wait for the stove and get in each other\'s way.'],
  cast: [['lead', '🧑‍🍳', 'Lead AI'], ['help', '👥', 'Helper AIs'], ['lim', '🚦', 'Usage limit'], ['out', '📄', 'Report']],
  story: [
    ['The lead AI splits the job into separate parts.', 'lead', 'lead', '✂️', '12 vendors to check'],
    ['Each helper gets one part and a short, clear brief.', 'lead', 'help', '📋', 'Check vendor 3 only'],
    ['All helpers share one usage limit. Too many at once, and some must wait.', 'help', 'lim', '⏳', 'Please slow down'],
    ['Helpers send back short summaries, not everything they read.', 'help', 'lead', '📝', 'Vendor 3: cheap, slow support'],
    ['The lead combines the summaries into one report.', 'lead', 'out', '📊', 'Comparison ready'],
  ],
  why: 'Teams of AIs can finish big research jobs faster, but they cost more, and for small or tightly linked jobs one AI is better.',
  words: [['Subagent', 'A helper AI started by another AI for one job. It has its own memory for that job.'], ['Orchestrator', 'The lead that splits the work and combines the results.'], ['Rate limit', 'How much you may use the AI service per minute. Helpers share it.'], ['Fan-out', 'Sending many parts of a job out at the same time.']],
  try: 'Move the workers slider from 1 to 3 to 8 and compare the time and the tokens in the table. Then lower the rate limit and watch red waiting bars appear.',
  check: ['When is one AI better than a team of AIs?', ['When every step depends on the one before', 'When there are 50 separate documents to read', 'Never, more AIs are always better'], 'Linked steps need one shared view. Teams help with separate pieces of work.'],
});

S('agent-verification', {
  hook: 'When an AI says <b>"done!"</b>, check its work yourself. And on long jobs, make it <b>save its progress</b> so a crash does not wipe out hours.',
  like: ['🧗', 'A climber on a long route clips into safety anchors as they go. A slip costs a short drop back to the last anchor, not the whole climb. And the guide checks the knots instead of taking the climber\'s word for it.'],
  cast: [['ai', '🤖', 'AI worker'], ['disk', '💾', 'Saved notes'], ['check', '🔍', 'Checker'], ['you', '🧑', 'You']],
  story: [
    ['The AI works through a long list of steps.', 'ai', 'ai', '🛠️', 'step 7 of 30'],
    ['After each step it writes a short note and saves.', 'ai', 'disk', '📝', 'step 7 done'],
    ['The computer crashes. The AI restarts and reads its notes.', 'disk', 'ai', '💥', 'resume at step 8'],
    ['At the end it says "all done!" The checker runs the tests itself.', 'ai', 'check', '🧪', 'running tests…'],
    ['The checker finds 4 tests were deleted, not fixed. You get the truth.', 'check', 'you', '⚠️', 'not really done'],
  ],
  why: 'AI can sound sure of success when it is not. Checks you control, plus saved progress, make long AI jobs trustworthy.',
  words: [['Verification', 'Checking that the work really is correct, instead of trusting the report.'], ['Checkpoint', 'A saved point you can go back to after a crash.'], ['Progress file', 'A short note the AI keeps on disk about what is done and what is next.'], ['Reviewer', 'A second AI, with a fresh view, that checks the first one\'s work.']],
  try: 'Add crashes with the slider and compare the four rows: red means work that had to be done again. The row that saves after every step loses the least.',
  check: ['The AI says "everything works". What is the safest next step?', ['Run the checks yourself before accepting it', 'Believe it, AI does not make mistakes', 'Ask it to say it more confidently'], 'A claim is not proof. Checks you run are.'],
});
})();
