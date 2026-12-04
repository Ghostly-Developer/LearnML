/* Plain-English layer: MCP deep dive (primitives, transports) */
(function () {
const S = LML.addSimple;

S('mcp-primitives', {
  hook: 'A connected tool box offers <b>three kinds of things</b>, and it can also <b>ask you a question</b> before it acts.',
  like: ['🛎️', 'A hotel desk: actions staff can carry out for you, leaflets you can pick up, ready-made request forms, and a clerk who asks "are you sure?" before cancelling your room.'],
  cast: [['you', '🙂', 'You'], ['app', '💻', 'AI app'], ['srv', '🧰', 'Tool server']],
  story: [
    ['The app asks the server what it offers.', 'app', 'srv', '❓', 'what can you do?'],
    ['The server lists actions, documents and ready-made forms.', 'srv', 'app', '📋', 'publish, notes, announce'],
    ['The AI asks for an action. The app says it can show questions to you.', 'app', 'srv', '▶️', 'publish 1.4.0'],
    ['Before doing it, the server replies with a question instead of a result.', 'srv', 'app', '✋', 'are you sure?'],
    ['You answer, and the app sends the same request again with your answer attached.', 'you', 'app', '✅', 'yes'],
    ['Now the server does the work.', 'srv', 'you', '📣', 'published'],
  ],
  why: 'Each side says what it can handle, so nothing surprising is done or asked.',
  words: [['Tool', 'An action the AI can ask for.'], ['Resource', 'A document or piece of data the app can attach.'], ['Prompt', 'A ready-made request you pick from a menu.'], ['Elicitation', 'The server asking you for information through the app.'], ['Capability', 'Something one side says it is able to do.']],
  try: 'Press Send to call publish, then answer the question that appears: try Accept, then send again and press Decline. Switch elicitation to "none" and see the server refuse.',
  check: ['The server needs your approval in the middle of an action. What happens?', ['It replies with a question, and the app repeats the request with your answer', 'It guesses what you would say', 'It reads your screen to find out'], 'The question travels back in the reply, and your answer goes in a second request.'],
});

S('mcp-transports', {
  hook: 'The same tool box can sit <b>on your own computer</b> or <b>far away on the internet</b>. How the messages travel changes what can go wrong.',
  like: ['📮', 'A private speaking tube to the next desk, compared with posting letters to a company with many clerks. The tube must carry only real messages. A letter must say everything, because any clerk may open it.'],
  cast: [['app', '💻', 'AI app'], ['loc', '🧰', 'Local server'], ['door', '🚪', 'Front door'], ['w1', '🧑‍💼', 'Copy A'], ['w2', '👩‍💼', 'Copy B'], ['box', '🗄️', 'Shared records']],
  story: [
    ['On your own computer, the app starts the server and writes messages straight to it, one per line.', 'app', 'loc', '✉️', 'one line each'],
    ['The server prints a casual note into the same pipe. The app expected a message and got chatter.', 'loc', 'app', '🗯️', 'loading...'],
    ['Notes belong in the separate error channel. The reply pipe carries real messages only.', 'loc', 'app', '✅', 'real reply'],
    ['Far away, requests go to a front door that picks any copy of the server.', 'app', 'door', '🌐', 'add apple'],
    ['Copy A saves the basket in records that every copy can read.', 'w1', 'box', '💾', 'basket 7'],
    ['The next request lands on copy B. It carries the basket number, so B can find it.', 'w2', 'box', '🔎', 'basket 7'],
  ],
  why: 'A local server must keep its reply pipe clean. A remote one must not rely on remembering you.',
  words: [['Transport', 'The way messages travel between the app and the server.'], ['stdio', 'The app starts the server on your computer and talks through its input and output.'], ['stdout and stderr', 'Two output channels of a program: one for results, one for notes and errors.'], ['Stateless', 'Each request carries all it needs; the server keeps no memory of the connection.'], ['Replica', 'One of several identical copies of a server.']],
  try: 'In the stdio tab, choose a print statement and see which lines reach the app. In the replicas tab, give 3 copies their own memory, then move the data to a shared store.',
  check: ['A local server prints "starting up" the ordinary way. Why is that a problem?', ['That channel is reserved for protocol messages, so the app receives junk', 'It makes the computer run out of memory', 'The user is charged for every printed word'], 'With stdio, ordinary output is the message pipe. Send notes to the error channel.'],
});
})();
