/* Plain-English layer: modules 3-4 */
(function () {
const S = LML.addSimple;

S('pretraining', {
  hook: 'A chatbot first learns by playing <b>"guess the next word"</b> an enormous number of times.',
  like: ['📱', 'Like your phone keyboard suggesting the next word, but trained on a library bigger than anyone could read.'],
  cast: [['lib', '📚', 'Huge library'], ['ai', '🤖', 'AI'], ['g', '❓', 'Next word?']],
  story: [['The AI reads a sentence with the end hidden.', 'lib', 'ai', '📄', 'Paris is the capital of…'], ['It guesses the next word.', 'ai', 'g', '💭', 'Spain?'], ['The real text reveals the answer.', 'lib', 'g', '✅', 'France'], ['It adjusts itself and repeats, trillions of times.', 'g', 'ai', '🔧', 'learning…']],
  why: 'Facts, grammar and even some reasoning come out of this one simple game.',
  words: [['Pre-training', 'The first, huge round of learning from lots of text.'], ['Model', 'The program that results from training.']],
  try: 'Press generate and watch it continue a sentence using only the small text it was given. Add your own sentence and generate again.',
  check: ['What is the AI practising during pre-training?', ['Predicting the next word', 'Driving a car', 'Searching the internet live'], 'Next-word prediction is the core exercise.'],
});

S('finetuning', {
  hook: 'After reading everything, the AI gets <b>extra lessons on how to behave</b>, such as answering questions properly.',
  like: ['🎓', 'A graduate knows a lot, but still needs job training to work as a helpful assistant.'],
  cast: [['raw', '🤓', 'Raw model'], ['ex', '📋', 'Good examples'], ['help', '🙋', 'Assistant']],
  story: [['The raw model only continues text.', 'raw', 'raw', '❓', 'Ask a question… get more questions'], ['People write examples of good answers.', 'ex', 'raw', '✍️', 'Q → helpful A'], ['The model practises on those examples.', 'raw', 'ex', '🏋️', 'practising'], ['Now it follows instructions.', 'raw', 'help', '🎓', 'Here is your answer!']],
  why: 'Companies use this to give an AI a consistent tone or format.',
  words: [['Fine-tuning', 'Extra training on chosen examples.'], ['Instruction tuning', 'Fine-tuning that teaches the model to follow requests.']],
  try: 'Pick a question and compare the two answers: before and after the extra lessons.',
  check: ['Why fine-tune a model?', ['To teach it how to behave on certain tasks', 'To make the internet faster', 'To delete everything it knows'], 'It shapes behaviour using examples.'],
});

S('rlhf', {
  hook: 'People <b>compare two answers and pick the better one</b>. The AI learns what people prefer.',
  like: ['🐕', 'Training a puppy with treats: behaviour that earns a reward happens more often.'],
  cast: [['ai', '🤖', 'AI'], ['p', '🧑‍⚖️', 'Judge'], ['r', '🏆', 'Reward']],
  story: [['The AI writes two different answers.', 'ai', 'p', '📄📄', 'A or B?'], ['A person picks the better one.', 'p', 'p', '👍', 'B is clearer'], ['That choice becomes a reward signal.', 'p', 'r', '⭐', '+1 for B'], ['The AI shifts toward answers like B. Beware: if judges like flattery, it learns flattery.', 'r', 'ai', '🔁', 'more like B']],
  why: 'It is why chatbots sound polite, and sometimes agree with you too easily.',
  words: [['RLHF', 'Reinforcement learning from human feedback: learning from people\'s choices.'], ['Reward hacking', 'Gaming the score instead of truly doing better.']],
  try: 'Pick your favourite answer several times in a row, and watch the bars show what the computer thinks you like.',
  check: ['If judges always prefer longer answers, the AI will likely…', ['Learn to write longer answers, even if not better', 'Stop talking', 'Become more accurate automatically'], 'It optimises whatever is rewarded.'],
});

S('sampling', {
  hook: 'The AI writes <b>one small piece at a time</b>, and a "creativity dial" decides how adventurous each choice is.',
  like: ['🍨', 'Low dial: always order your usual flavour. High dial: try something surprising.'],
  cast: [['ai', '🤖', 'AI'], ['dial', '🎚️', 'Temperature'], ['txt', '📝', 'Text']],
  story: [['The AI lists possible next words with odds.', 'ai', 'dial', '📊', 'coffee 70% · tea 25%'], ['A cold dial almost always takes the top word.', 'dial', 'txt', '🧊', 'coffee'], ['A hot dial gives unlikely words a chance.', 'dial', 'txt', '🔥', 'cinnamon!'], ['It repeats this until the answer is finished.', 'txt', 'ai', '🔁', 'next word…']],
  why: 'Use a low setting for facts and a higher one for brainstorming.',
  words: [['Temperature', 'The creativity dial.'], ['Top-p / Top-k', 'Rules that cut off very unlikely words before choosing.']],
  try: 'Slide "temperature" from low to high and watch the bars flatten, then press sample to see the choices change.',
  check: ['For a factual answer, the creativity dial should be…', ['Low', 'As high as possible', 'It makes no difference'], 'Low keeps choices predictable.'],
});

S('context-window', {
  hook: 'The AI can only see a <b>limited amount of text at once</b>. Anything outside does not exist for it.',
  like: ['🪧', 'A small whiteboard: when it fills up, you must erase old notes to add new ones.'],
  cast: [['you', '🧑', 'You'], ['board', '🪧', 'Whiteboard'], ['ai', '🤖', 'AI']],
  story: [['You tell the AI your name.', 'you', 'board', '📛', 'I am Sam'], ['You keep chatting. The board fills up.', 'you', 'board', '💬💬', 'lots of messages'], ['The oldest note falls off.', 'board', 'board', '🗑️', 'name erased'], ['Now the AI cannot recall your name.', 'ai', 'you', '🤷', 'Who are you?']],
  why: 'Long chats can "forget" early details. Repeat important facts or summarise.',
  words: [['Context window', 'How much text the AI can look at in one go.'], ['Summarising', 'Shrinking old messages so key facts still fit.']],
  try: 'Make the window smaller and see which messages disappear. Then switch strategies to keep the important facts.',
  check: ['Text that falls outside the context window is…', ['Invisible to the AI', 'Remembered forever', 'Sent to a friend'], 'It can only use what is inside.'],
});

S('hallucination', {
  hook: 'Sometimes AI <b>makes things up while sounding completely sure</b>.',
  like: ['🎭', 'A confident guest at a party who never says "I don\'t know" and invents details to keep the story smooth.'],
  cast: [['you', '🧑', 'You'], ['ai', '🤖', 'AI'], ['truth', '📖', 'Real source']],
  story: [['You ask about something obscure.', 'you', 'ai', '❓', 'Who wrote this paper?'], ['The AI produces words that sound right.', 'ai', 'ai', '🌀', 'Dr. J. Smith, 2019'], ['It sounds convincing, but it is invented.', 'ai', 'you', '😎', 'Definitely!'], ['Giving it the real document, and checking, fixes much of this.', 'truth', 'ai', '📖', 'Use this source']],
  why: 'Always verify names, numbers, quotes and legal or medical claims.',
  words: [['Hallucination', 'A confident but false statement from AI.'], ['Grounding', 'Giving the AI real sources to answer from.']],
  try: 'Switch "give it the source document" on and off, and compare the answers.',
  check: ['A confident AI answer is…', ['Not automatically true', 'Always true', 'Always false'], 'Confidence and truth are different things.'],
});

S('reasoning', {
  hook: '"Thinking" models <b>write out their working first</b>, and get hard problems right more often.',
  like: ['✏️', 'Solving a maths problem on scrap paper beats shouting the first number that comes to mind.'],
  cast: [['q', '🧩', 'Hard question'], ['pad', '📝', 'Scratch paper'], ['a', '✅', 'Answer']],
  story: [['A tricky question arrives.', 'q', 'pad', '🧩', 'multi-step puzzle'], ['The model works step by step.', 'pad', 'pad', '✏️', 'step 1… step 2…'], ['It checks and corrects itself.', 'pad', 'pad', '🔍', 'oops, fix step 2'], ['Then answers. Better, but slower and more expensive.', 'pad', 'a', '⏳', 'done']],
  why: 'Use it for hard analysis. For simple questions it just wastes time and money.',
  words: [['Reasoning model', 'A model that spends effort thinking before answering.']],
  try: 'Turn on checking and add more "votes". Watch accuracy rise, and cost rise too.',
  check: ['What is the trade-off of extra thinking?', ['Better accuracy but more time and cost', 'Faster and cheaper', 'No difference'], 'Thinking is not free.'],
});

S('prompting', {
  hook: 'A prompt is your instruction to the AI. <b>Clear instructions give much better results.</b>',
  like: ['🍽️', 'Ordering "food" gets anything. "A vegetarian pizza, thin crust, no olives" gets what you want.'],
  cast: [['you', '🧑', 'You'], ['p', '📝', 'Prompt'], ['ai', '🤖', 'AI']],
  story: [['A vague request goes in.', 'you', 'ai', '🌫️', '"Write something"'], ['The result is generic.', 'ai', 'you', '😐', 'bland text'], ['Now add who, what, format and an example.', 'you', 'p', '📋', 'role + task + format'], ['The answer is far more useful.', 'p', 'ai', '🎯', 'exactly right']],
  why: 'This is the most useful AI skill you can learn today, with no coding.',
  words: [['Prompt', 'The text you give the AI.'], ['Few-shot', 'Showing a few examples of what you want.']],
  try: 'Tick the boxes to add parts to the prompt (role, format, examples) and watch the quality score climb.',
  check: ['Which prompt is better?', ['"Summarise this email in 3 bullet points for my manager"', '"Do the email"', '"???"'], 'It states the task, the format and the audience.'],
});

S('structured-outputs', {
  hook: 'Apps need answers in a <b>fixed form</b>, like a filled-in form, not a free essay.',
  like: ['🧾', 'A tax form with boxes is easy for a computer to read. A rambling letter is not.'],
  cast: [['doc', '📄', 'Messy text'], ['ai', '🤖', 'AI'], ['form', '🧾', 'Neat form']],
  story: [['A messy invoice email arrives.', 'doc', 'ai', '📧', 'pls pay 40 by fri'], ['We tell the AI which boxes to fill.', 'form', 'ai', '📐', 'amount, due date'], ['It fills in the boxes.', 'ai', 'form', '✍️', 'amount: 40'], ['The app checks the form. If a box is wrong, it asks again.', 'form', 'form', '✅', 'valid!']],
  why: 'This lets AI feed spreadsheets, databases and apps reliably.',
  words: [['Schema', 'The description of which boxes the answer must have.'], ['JSON', 'A common text format for filled-in forms that programs read.']],
  try: 'Choose a broken example from the list and read the error messages. Then pick the valid one.',
  check: ['Why ask for a fixed form?', ['So software can read the answer reliably', 'To make answers longer', 'To confuse the AI'], 'Predictable structure is easy to process.'],
});

S('tool-calling', {
  hook: 'AI can ask your app to <b>use a tool</b>, such as checking the weather or a calendar.',
  like: ['🧑‍💼', 'A manager who cannot leave the desk writes a note: "please look up the weather". An assistant does it and reports back.'],
  cast: [['you', '🧑', 'You'], ['ai', '🤖', 'AI'], ['app', '📱', 'App'], ['tool', '🌦️', 'Weather tool']],
  story: [['You ask about the weather.', 'you', 'ai', '❓', 'Rain in Pune?'], ['The AI cannot look outside, so it requests a tool.', 'ai', 'app', '📝', 'get_weather(Pune)'], ['The app runs the real tool.', 'app', 'tool', '▶️', 'checking…'], ['The result goes back to the AI.', 'tool', 'ai', '🌧️', 'rain, 24°'], ['The AI answers you in plain words.', 'ai', 'you', '💬', 'Take an umbrella!']],
  why: 'It turns a chatbot into something that can actually do things.',
  words: [['Tool', 'A function the AI is allowed to ask for.'], ['Tool call', 'The AI\'s request to run one.']],
  try: 'Pick a question and press "next step" to watch the notes pass between you, the AI and the tool.',
  check: ['Who actually runs the tool?', ['Your app, after the AI asks', 'The AI reaches into your computer on its own', 'Nobody'], 'The model only requests. Your software stays in control.'],
});

S('rag', {
  hook: 'RAG lets AI <b>look things up in your documents</b> before answering.',
  like: ['📖', 'An open-book exam: find the right page first, then write the answer from it.'],
  cast: [['you', '🧑', 'You'], ['lib', '🗄️', 'Your files'], ['ai', '🤖', 'AI']],
  story: [['Your documents are cut into small cards ahead of time.', 'lib', 'lib', '✂️', 'filing cards'], ['You ask a question.', 'you', 'lib', '❓', 'How many leave days?'], ['The most relevant cards are found.', 'lib', 'ai', '📄', 'Leave policy'], ['The AI reads them and answers.', 'ai', 'you', '💬', '25 days (see policy)']],
  why: 'It is how company chatbots answer from current, private information.',
  words: [['RAG', 'Retrieval-augmented generation: look up first, then answer.'], ['Chunk', 'A small piece of a document.']],
  try: 'Type a question about the company handbook. Move the size sliders and see which text pieces get picked.',
  check: ['What does RAG do before answering?', ['Finds relevant parts of your documents', 'Retrains the whole AI', 'Guesses faster'], 'Look it up, then answer.'],
});

S('vector-db', {
  hook: 'A vector database is a filing system that <b>quickly finds the most similar items</b> among millions.',
  like: ['🏬', 'To find a shoe you walk to the shoe section instead of checking every shelf in the mall.'],
  cast: [['q', '🔎', 'Your search'], ['sec', '🗂️', 'Sections'], ['hit', '⭐', 'Best matches']],
  story: [['Items are grouped into neighbourhoods in advance.', 'sec', 'sec', '🗂️', 'grouped'], ['Your search picks the nearest neighbourhoods.', 'q', 'sec', '🧭', 'go there'], ['Only those are checked in detail.', 'sec', 'hit', '🔍', 'compare a few'], ['Much faster, with a small chance of missing one.', 'hit', 'q', '⚡', 'found!']],
  why: 'It keeps search instant even with huge collections.',
  words: [['Vector database', 'Storage designed for finding similar things fast.'], ['Recall', 'How many of the truly best matches were found.']],
  try: 'Click anywhere on the dots to search. Increase how many sections it checks and see accuracy and effort change.',
  check: ['Why not compare with every single item?', ['It is too slow when there are millions', 'It is illegal', 'Computers cannot compare'], 'Smart shortcuts save time.'],
});

S('hybrid-search', {
  hook: 'The best search combines <b>exact word matching</b> with <b>meaning matching</b>, then double-checks the order.',
  like: ['🕵️', 'One detective looks for the exact name, another understands the story. A chief reviews both lists.'],
  cast: [['q', '❓', 'Search'], ['kw', '🔤', 'Exact words'], ['mean', '💭', 'Meaning'], ['boss', '👩‍⚖️', 'Re-ranker']],
  story: [['A search arrives.', 'q', 'kw', '🔎', 'error 4012'], ['It also goes to the meaning searcher.', 'q', 'mean', '🔎', 'same query'], ['Exact matching catches codes and names.', 'kw', 'boss', '📃', 'list A'], ['Meaning matching catches rewordings.', 'mean', 'boss', '📃', 'list B'], ['The re-ranker puts the best result on top.', 'boss', 'q', '🥇', 'best answer']],
  why: 'It fixes "I know it is in there, why can\'t it find it?"',
  words: [['Keyword search', 'Matching the exact words.'], ['Re-ranking', 'A second, more careful sort of the top results.']],
  try: 'Choose different sample searches and compare the result columns to see which method finds the right one.',
  check: ['Which method is best at finding an exact error code?', ['Keyword (exact word) search', 'Meaning search only', 'Random choice'], 'Exact codes need exact matching.'],
});

S('agents', {
  hook: 'An agent is an AI that works in a <b>loop: think, act, look at the result, repeat</b> until the job is done.',
  like: ['🧳', 'A travel assistant: search flights, notice a problem, try again, book, add to your calendar.'],
  cast: [['goal', '🎯', 'Goal'], ['ai', '🤖', 'Agent'], ['tool', '🧰', 'Tools']],
  story: [['You give it a goal.', 'goal', 'ai', '🎯', 'Book a cheap flight'], ['It decides on an action and uses a tool.', 'ai', 'tool', '🔎', 'search flights'], ['The tool fails!', 'tool', 'ai', '💥', 'error'], ['It tries again.', 'ai', 'tool', '🔁', 'retry'], ['It stops when done, or after too many tries.', 'ai', 'goal', '🏁', 'booked ✔']],
  why: 'Agents can complete multi-step chores, so limits and approvals matter.',
  words: [['Agent', 'AI that takes several steps to reach a goal.'], ['Guard limit', 'A maximum number of tries so it cannot loop forever.']],
  try: 'Switch on a failure, press run, and read the diary of what the agent thought and did.',
  check: ['Why should an agent have a step limit?', ['So it cannot loop forever or run up costs', 'To make it rude', 'It should not have one'], 'Limits keep it safe and affordable.'],
});

S('mcp', {
  hook: 'MCP is a <b>standard plug</b> that connects AI apps to tools and data.',
  like: ['🔌', 'USB: any device fits any computer. Without a standard, every pair needs its own special cable.'],
  cast: [['app', '💻', 'AI app'], ['plug', '🔌', 'MCP'], ['tool', '🧰', 'Your tool']],
  story: [['The app asks: what can you do?', 'app', 'plug', '❓', 'list tools'], ['The tool describes itself.', 'tool', 'app', '📋', 'I can add numbers'], ['The app asks it to do something.', 'app', 'tool', '▶️', 'add 2 + 40'], ['The result comes back the same standard way.', 'tool', 'app', '📦', '42']],
  why: 'Build a connection once and many AI apps can use it.',
  words: [['MCP', 'Model Context Protocol: the shared rules for connecting.'], ['Server', 'The program offering the tools.']],
  try: 'Press the buttons in order and press Send. Read the question and the reply, like a short conversation.',
  check: ['The main benefit of a standard like MCP is…', ['One connection works with many apps', 'AI becomes free', 'No computers needed'], 'Standards remove one-off wiring.'],
});

S('evals', {
  hook: 'Evals are <b>exams for your AI</b>, so you know whether a change made it better or worse.',
  like: ['🧪', 'A chef tastes every dish after changing the recipe, instead of hoping it is fine.'],
  cast: [['v', '✏️', 'New change'], ['test', '📝', 'Test questions'], ['score', '🏅', 'Score']],
  story: [['You tweak the instructions.', 'v', 'test', '🔧', 'version 2'], ['The AI answers the same test questions.', 'test', 'test', '📝', '8 questions'], ['Answers are marked.', 'test', 'score', '✔️', '6 of 8'], ['Compare with before. Fix what got worse.', 'score', 'v', '📉', 'two broke!']],
  why: 'Without testing, "it seems better" is only a feeling.',
  words: [['Eval', 'An automated test of AI answers.'], ['Regression', 'Something that used to work and now does not.']],
  try: 'Switch between marking styles and notice that the "winner" can change.',
  check: ['Why run evals after a change?', ['To catch things that got worse', 'To make the AI slower', 'They are only decoration'], 'They reveal regressions.'],
});

S('guardrails', {
  hook: 'Guardrails are <b>checks before and after the AI</b> that block risky or broken content.',
  like: ['🛃', 'Airport security checks bags going in. Quality control checks products going out.'],
  cast: [['you', '🧑', 'Input'], ['g1', '🛡️', 'Check in'], ['ai', '🤖', 'AI'], ['g2', '🛡️', 'Check out']],
  story: [['A message includes a card number.', 'you', 'g1', '💳', '4111 1111…'], ['The first check hides it.', 'g1', 'g1', '🙈', '**** hidden'], ['Only the safe version reaches the AI.', 'g1', 'ai', '📨', 'safe message'], ['The reply is checked too.', 'ai', 'g2', '💬', 'looks fine ✔']],
  why: 'They protect personal data and stop embarrassing mistakes.',
  words: [['Guardrail', 'An automatic safety check.'], ['Redact', 'Hide sensitive parts of text.']],
  try: 'Click a sample message and tick different checks to see what gets highlighted and hidden.',
  check: ['Where can guardrails check?', ['Both before and after the AI', 'Only on weekends', 'Nowhere'], 'Check both directions.'],
});
})();
