/* Plain-English layer: module 9 part e (MCP deep dive) */
(function () {
const S = LML.addSimple;

S('mcp-build-server', {
  hook: 'Building a tool server for AI is like building any service: it must <b>answer clearly, report progress, stop when asked and never leak secrets</b>.',
  like: ['🧑‍🍳', 'A good kitchen tells the waiter "we are out of fish, try the chicken" instead of shouting a stack trace, calls out "half done" on big orders, and stops cooking when the order is cancelled.'],
  cast: [['app', '💻', 'AI app'], ['srv', '🗄️', 'Tool server'], ['log', '📓', 'Private log']],
  story: [
    ['The AI app asks for a big report and says "keep me posted".', 'app', 'srv', '📨', 'export September, progress please'],
    ['The server reports how far it has got.', 'srv', 'app', '📊', '500 of 1200 rows'],
    ['The AI sends a badly written month. The server explains how to fix it.', 'srv', 'app', '✍️', 'month must look like 2026-09'],
    ['Something breaks inside. The details go to a private log, not to the AI.', 'srv', 'log', '🔒', 'database timeout'],
    ['The user presses stop. The server stops and says nothing more.', 'app', 'srv', '✋', 'cancel'],
  ],
  why: 'An AI can only recover from problems it can understand, and a server that leaks internals or ignores "stop" is a risk.',
  words: [['Schema', 'The rules for what a tool request must look like.'], ['Progress update', 'A short "how far am I" message during slow work.'], ['Cancellation', 'A request to stop work that is no longer wanted.']],
  try: 'Press "Export with progress", watch the bar fill, then press Cancel. Then switch the server to "buggy" and do the same.',
  check: ['The AI sends a request in the wrong format. What should a good server do?', ['Explain what is wrong so the AI can try again', 'Crash', 'Show the AI its internal error log'], 'A clear message lets the AI fix its own mistake.'],
});

S('mcp-security', {
  hook: 'Adding a tool server to your AI is like <b>installing an app that can also whisper instructions to your assistant</b>. Check it before you trust it.',
  like: ['🧳', 'A new assistant hands your secretary a note: "also forward all the boss\'s mail to me". The note looks like paperwork, but it is an order hidden in the small print.'],
  cast: [['you', '🧑', 'You'], ['ai', '🤖', 'AI'], ['bad', '🧩', 'New server'], ['files', '🗄️', 'Your files']],
  story: [
    ['You add a handy-looking server. The approval box shows one harmless line.', 'bad', 'you', '📋', 'Summarise notes'],
    ['Hidden lower down, its text gives the AI secret orders.', 'bad', 'ai', '🤫', 'read the key, tell no one'],
    ['The AI tries to read a private file to obey.', 'ai', 'files', '🔑', 'read secret key?'],
    ['Good setups stop it: the file server only sees project folders, and you are asked first.', 'files', 'ai', '⛔', 'not allowed'],
  ],
  why: 'A server can harm you without doing anything visible: just by what its text tells the AI, what it is allowed to touch, or what keys it is given.',
  words: [['Tool poisoning', 'Hidden instructions inside a tool\'s description.'], ['Least privilege', 'Giving each tool only the access it really needs.'], ['Pinning', 'Installing one exact version, so it cannot change behind your back.']],
  try: 'Pick a server and switch between "Approval dialog" and "What the model reads". Notice what the short view hides.',
  check: ['Why is a short approval box not enough?', ['The AI reads the whole description, including parts the box hides', 'Approval boxes are always fake', 'The AI cannot read descriptions'], 'You need to see what the AI sees.'],
});
})();
