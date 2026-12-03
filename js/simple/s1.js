/* Plain-English layer: modules 1-2 */
(function () {
const S = LML.addSimple;

S('vectors', {
  hook: 'Computers cannot understand words or pictures directly. So AI turns <b>everything into lists of numbers</b>.',
  like: ['🗺️', 'A map position is two numbers (across and up). Two places with similar numbers are close together. AI does the same with ideas, using hundreds of numbers instead of two.'],
  cast: [['word', '🐶', 'A word'], ['num', '🔢', 'Numbers'], ['map', '🗺️', 'Idea map']],
  story: [['The AI receives the word "puppy".', 'word', 'word', '🐶', 'puppy'], ['It turns the word into a list of numbers.', 'word', 'num', '✏️', '[0.9, 0.2, 0.7]'], ['Those numbers are a position on a giant map of ideas.', 'num', 'map', '📍', 'Placed!'], ['"Dog" lands nearby. "Car" lands far away. Close means similar.', 'map', 'map', '🐕', 'dog is next door']],
  why: 'This is how a search can find "holiday policy" when you typed "time off".',
  words: [['Vector', 'A list of numbers that describes something.'], ['Matrix', 'A table of numbers. AI uses it to transform one list of numbers into another.'], ['Similarity', 'A score for how closely two lists of numbers point the same way.']],
  try: 'Grab the tip of an arrow and drag it. When both arrows point the same way, the similarity score gets close to 1.',
  check: ['Why does AI turn words into numbers?', ['So it can calculate which things are similar', 'To make the words secret', 'Because numbers take less paper'], 'With numbers, "similar meaning" becomes something a computer can measure.'],
});

S('probability', {
  hook: 'AI never "knows" the answer for sure. It gives <b>odds</b> to every possible answer.',
  like: ['🌦️', 'Like a weather forecast: "70% chance of rain". Not a promise, just a well-informed guess.'],
  cast: [['q', '❓', 'Question'], ['ai', '🤖', 'AI'], ['odds', '📊', 'Odds']],
  story: [['You start a sentence: "The sky is…"', 'q', 'ai', '💬', 'The sky is…'], ['The AI scores every word that could come next.', 'ai', 'odds', '🧮', 'scoring…'], ['"blue" gets 80%, "grey" 15%, "pizza" almost 0%.', 'odds', 'odds', '📊', 'blue 80%'], ['It picks one, usually a likely one.', 'odds', 'q', '🎲', 'blue']],
  why: 'It explains why the same question can get slightly different answers, and why a confident answer can still be wrong.',
  words: [['Probability', 'A number from 0% to 100% saying how likely something is.'], ['Distribution', 'The full list of odds for all the options.'], ["Bayes' rule", 'A way to update your belief when new evidence arrives.']],
  try: 'Move the sliders up and down and watch the bars. Giving one option a higher score takes share away from the others, because the total is always 100%.',
  check: ['An AI says an answer is 80% likely. What does that mean?', ['It is a good guess, but can still be wrong', 'It is guaranteed to be correct', 'It checked 80 websites'], 'Odds are not guarantees.'],
});

S('learning-types', {
  hook: 'Computers learn in two main ways: <b>with an answer sheet</b>, or by <b>spotting patterns on their own</b>.',
  like: ['🧺', 'With a teacher: "this is an apple, this is a banana". Without a teacher: you are handed mixed fruit and sort it into piles that look alike.'],
  cast: [['data', '🍎', 'Examples'], ['teach', '🧑‍🏫', 'Labels'], ['m', '🤖', 'Computer']],
  story: [['With labels: each example comes with the right answer.', 'teach', 'data', '🏷️', 'spam / not spam'], ['The computer studies many labelled examples.', 'data', 'm', '📚', 'I see a pattern'], ['Now it can label new things it has never seen.', 'm', 'm', '✅', 'This one is spam'], ['Without labels, it just groups similar things together.', 'data', 'm', '🧺', 'Three groups found']],
  why: 'Spam filters learn from labels. "Customers like you" groups are often found without any.',
  words: [['Supervised learning', 'Learning from examples that include the right answer.'], ['Unsupervised learning', 'Finding groups or patterns with no answers given.'], ['Label', 'The correct answer attached to an example.']],
  try: 'Click on the picture to add dots. Switch between the two modes: one colours areas using your labels, the other groups dots by itself.',
  check: ['Sorting customers into groups without telling the computer the group names is…', ['Unsupervised learning', 'Supervised learning', 'Not learning at all'], 'No answer sheet, so it finds the groups itself.'],
});

S('loss', {
  hook: 'To improve, a model needs a <b>score for how wrong it is</b>. That score is called the loss.',
  like: ['🎯', 'Throwing darts: measure how far each dart lands from the centre. Smaller distance, better throw.'],
  cast: [['m', '🤖', 'Model'], ['g', '🎯', 'Right answer'], ['s', '📏', 'Wrongness']],
  story: [['The model makes a guess.', 'm', 'g', '🎈', 'House price: 200k'], ['The real answer was different.', 'g', 'g', '🏠', 'Actually 250k'], ['We measure the gap.', 'g', 's', '📏', 'Off by 50k'], ['The model changes itself to make that number smaller.', 's', 'm', '🔧', 'Adjusting…']],
  why: 'Everything an AI "learns" is really just making this one number go down.',
  words: [['Loss', 'One number: how wrong the model is. Lower is better.'], ['Training', 'Repeatedly adjusting the model to lower the loss.']],
  try: 'Move the two sliders to tilt and lift the line. Watch the error number shrink as the line gets closer to the dots.',
  check: ['A smaller loss means…', ['The model is less wrong', 'The model is slower', 'The model forgot things'], 'Loss measures wrongness.'],
});

S('gradient-descent', {
  hook: 'A model improves by taking <b>many tiny steps downhill</b> toward fewer mistakes.',
  like: ['⛰️', 'You are on a foggy mountain and want the valley. You cannot see far, so you feel which way slopes down and take a small step. Repeat.'],
  cast: [['top', '⛰️', 'Many mistakes'], ['walk', '🚶', 'Model'], ['val', '🏕️', 'Few mistakes']],
  story: [['The model starts out making lots of mistakes.', 'walk', 'top', '😵', 'High error'], ['It works out which direction reduces the error.', 'top', 'walk', '🧭', 'Downhill is that way'], ['It takes a small step.', 'top', 'val', '👣', 'A little better'], ['Too big a step overshoots the valley. Too small takes forever.', 'val', 'val', '⚖️', 'Step size matters']],
  why: 'This loop, repeated billions of times, is how every large AI model was built.',
  words: [['Gradient descent', 'Stepping downhill to reduce mistakes.'], ['Learning rate', 'How big each step is.'], ['Backpropagation', 'Working out which internal setting caused how much of the mistake.']],
  try: 'Press "step" or "run" and watch the ball roll downhill. Then make the step size very big and see it jump around wildly.',
  check: ['What happens if each step is far too big?', ['It can overshoot and never settle', 'It learns instantly and perfectly', 'Nothing changes'], 'Giant steps leap right over the valley.'],
});

S('overfitting', {
  hook: 'A model can <b>memorise</b> instead of <b>understand</b>. We catch that by testing it on things it never saw.',
  like: ['📝', 'A student who memorises last year\'s exam answers scores 100% on that paper and fails the new one.'],
  cast: [['book', '📚', 'Practice'], ['m', '🤖', 'Model'], ['exam', '📝', 'New exam']],
  story: [['The model studies practice examples.', 'book', 'm', '📖', 'studying'], ['A lazy model just memorises them.', 'm', 'm', '🧠', '100% on practice!'], ['We give it a new exam it has never seen.', 'exam', 'm', '❓', 'New questions'], ['Memorising fails. Real understanding passes.', 'm', 'exam', '📉', 'Only 40%…']],
  why: 'It is why a demo that looks perfect can fail with real customers.',
  words: [['Overfitting', 'Memorising the practice data instead of learning the pattern.'], ['Test set', 'Examples kept hidden until the final check.']],
  try: 'Increase the "degree" slider. The curve gets wigglier and hugs the practice dots, but its error on the new dots gets worse.',
  check: ['How do you find out if a model only memorised?', ['Test it on data it never saw', 'Ask it nicely', 'Train it on the same data again'], 'New data exposes memorising.'],
});

S('neural-nets', {
  hook: 'A neural network is <b>many tiny calculators in layers</b>, each passing its result to the next.',
  like: ['🏭', 'An assembly line: the first workers spot simple things (edges), the next combine them (shapes), the last decide ("it is a cat").'],
  cast: [['in', '🖼️', 'Picture'], ['a', '🔎', 'Edges'], ['b', '🧩', 'Shapes'], ['out', '🐱', 'Answer']],
  story: [['A picture goes in as numbers.', 'in', 'a', '🔢', 'pixels'], ['The first layer notices simple lines.', 'a', 'b', '📏', 'edges'], ['The next layer combines lines into shapes.', 'b', 'out', '🔺', 'pointy ears'], ['The last layer decides. Training tunes every worker.', 'out', 'out', '🐱', 'Cat!']],
  why: 'Face unlock, voice assistants and chatbots are all neural networks.',
  words: [['Layer', 'One row of tiny calculators.'], ['Weight', 'A dial that controls how much one calculator listens to another.']],
  try: 'Press Run and watch the coloured background bend until it separates the two colours of dots.',
  check: ['What changes while a neural network learns?', ['The strength of its connections (weights)', 'The colour of the computer', 'The questions people ask'], 'Learning means tuning those dials.'],
});

S('embeddings', {
  hook: 'An embedding places every word or item on a <b>map of meaning</b>, so similar things sit close together.',
  like: ['🛒', 'In a supermarket, apples sit next to pears, not next to batteries. Embeddings arrange ideas the same way.'],
  cast: [['w', '👑', '"king"'], ['m', '🤖', 'AI'], ['map', '🗺️', 'Meaning map']],
  story: [['A word goes in.', 'w', 'm', '👑', 'king'], ['It gets a position on the meaning map.', 'm', 'map', '📍', 'near "queen"'], ['Directions have meaning: king − man + woman…', 'map', 'map', '➕', '…lands near queen'], ['Searching means finding the nearest neighbours.', 'map', 'm', '🔎', 'closest matches']],
  why: 'It powers "you might also like" and searches that understand what you meant.',
  words: [['Embedding', 'The position (list of numbers) of something on the meaning map.'], ['Nearest neighbour', 'The item closest to yours on that map.']],
  try: 'Click a word on the map to see which words live closest to it.',
  check: ['Two words with similar meaning will…', ['Sit close together on the map', 'Always start with the same letter', 'Be the same length'], 'Closeness stands for similar meaning.'],
});

S('tokenization', {
  hook: 'AI does not read whole words. It reads <b>word pieces</b> called tokens.',
  like: ['🧱', 'Like Lego: a few thousand bricks can build millions of words.'],
  cast: [['t', '📄', 'Your text'], ['cut', '✂️', 'Cutter'], ['ai', '🤖', 'AI']],
  story: [['You type a long word.', 't', 'cut', '📝', 'unbelievable'], ['It is cut into familiar pieces.', 'cut', 'cut', '✂️', 'un · believ · able'], ['Each piece becomes an ID number for the AI.', 'cut', 'ai', '🔢', '412 · 9981 · 77'], ['You usually pay per token, and there is a limit on how many fit.', 'ai', 'ai', '💰', 'counting tokens']],
  why: 'Tokens decide the price of using AI and how much text it can read at once.',
  words: [['Token', 'A piece of text, often part of a word. Roughly ¾ of an English word.'], ['Context limit', 'The maximum number of tokens the AI can look at.']],
  try: 'Type your own sentence and move the "merges" slider. Watch tiny letters join into bigger pieces.',
  check: ['Why do tokens matter to your bill?', ['AI services usually charge per token', 'Each token is a separate computer', 'They do not matter'], 'More text means more tokens and more cost.'],
});

S('attention', {
  hook: 'Attention lets the AI work out <b>which other words matter</b> to understand each word.',
  like: ['🔦', 'Reading "it was too tired", you glance back to find what "it" means. Attention is that glance, done for every word at once.'],
  cast: [['it', '❔', '"it"'], ['animal', '🐕', '"animal"'], ['street', '🛣️', '"street"']],
  story: [['"The animal didn\'t cross the street because it was too tired."', 'it', 'it', '❔', 'Who is "it"?'], ['The word "it" looks at the other words.', 'it', 'street', '🔦', 'street? unlikely'], ['A tired thing is probably alive.', 'it', 'animal', '🔦', 'animal? yes!'], ['So "it" borrows meaning from "animal".', 'animal', 'it', '💡', 'it = the animal']],
  why: 'This one idea (the transformer) is behind every modern chatbot.',
  words: [['Transformer', 'The design used by today\'s language AIs.'], ['Attention', 'Scoring how much each word should listen to each other word.']],
  try: 'Switch the last word between "tired" and "wide" and see "it" change what it looks at.',
  check: ['What does attention help with?', ['Working out which words relate to each other', 'Making text bigger', 'Saving electricity'], 'It connects related words, even far apart.'],
});

S('cnn-rnn', {
  hook: 'Before transformers, AI used <b>special designs for pictures (CNN)</b> and <b>for sequences (RNN)</b>.',
  like: ['🔍', 'A CNN slides a small magnifying glass over a photo. An RNN reads a story one word at a time while keeping notes.'],
  cast: [['img', '🖼️', 'Photo'], ['lens', '🔍', 'Magnifier'], ['res', '📐', 'Edges found']],
  story: [['A small window looks at one patch of the picture.', 'img', 'lens', '🟦', 'patch 1'], ['It slides across the whole image.', 'lens', 'img', '➡️', 'next patch'], ['It records where it saw a pattern, like an edge.', 'lens', 'res', '📏', 'edge here!'], ['RNNs instead keep a memory that slowly fades over long text.', 'res', 'res', '🫧', 'memory fades']],
  why: 'CNNs still power much photo and medical-scan analysis.',
  words: [['CNN', 'A network that scans images with small windows.'], ['RNN', 'A network that reads in order while keeping a short memory.']],
  try: 'Draw on the pixel grid, then pick the "vertical edge" filter to see it light up where lines are.',
  check: ['What does a CNN do?', ['Scans small patches of an image for patterns', 'Reads minds', 'Only stores photos'], 'A small sliding window finds patterns.'],
});
})();
