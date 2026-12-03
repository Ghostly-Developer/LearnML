/* Plain-English layer: classic machine learning (part a) */
(function () {
const S = LML.addSimple;

S('regression', {
  hook: 'One of the oldest ways a computer learns: <b>draw the line that best fits the examples</b>, then read new answers off it.',
  like: ['📏', 'Plot the sizes and prices of houses on paper, lay a ruler through the middle of the dots, and use the ruler to guess the price of a house you have not seen.'],
  cast: [['data', '🏠', 'Past sales'], ['ai', '🤖', 'Computer'], ['line', '📏', 'Best line'], ['new', '❓', 'New house']],
  story: [['The computer gets many examples: size and price.', 'data', 'ai', '📋', '80 m², 210k'], ['It starts with a poor line and measures how far it misses.', 'ai', 'line', '📉', 'way off'], ['Step by step it tilts and shifts the line to miss by less.', 'line', 'line', '🔧', 'better…'], ['For a new house, it reads the price from the line.', 'new', 'line', '🏡', '100 m²?'], ['For yes-or-no questions, a cousin of this method gives a chance instead, such as 80% likely.', 'line', 'new', '🎯', '80% yes']],
  why: 'Price estimates, delivery times and risk scores often come from this. It is simple enough that people can check why it said what it said.',
  words: [['Regression', 'Learning to predict a value from examples.'], ['Feature', 'A piece of information used to predict, such as size.'], ['Weight', 'How much one feature pushes the prediction up or down.'], ['Logistic regression', 'The yes-or-no version: it answers with a probability.'], ['Gradient descent', 'Improving the line by many small steps that each reduce the error.']],
  try: 'Tick "Standardise the feature" (it puts the numbers on a friendlier scale), move the learning rate to about 0.1 and press "50 steps" to watch the line settle onto the dots. Then open the other tab and try the "Ring" shape.',
  check: ['A straight line is fitted to past house sales. What is it for?', ['Estimating the price of a house not yet sold', 'Storing every past sale exactly', 'Proving that size is the only thing that matters'], 'The line summarises the pattern so it can be applied to new cases.'],
});

S('metrics', {
  hook: 'A yes/no AI can be wrong in <b>two different ways</b>: raising a false alarm, or missing the real thing.',
  like: ['🚨', 'A smoke alarm. Set it very sensitive and it screams every time you make toast. Set it very calm and it might sleep through a real fire. You have to choose the balance.'],
  cast: [['case', '📨', 'Emails'], ['ai', '🤖', 'Spam filter'], ['bin', '🗑️', 'Spam folder'], ['you', '🧑', 'You']],
  story: [['Emails arrive. Only a few of them are spam.', 'case', 'ai', '📨', '100 emails, 5 spam'], ['The filter gives each one a "how spammy" score and moves high scores away.', 'ai', 'bin', '📊', 'above the line'], ['It catches most spam, but one friendly email lands in the bin too: a false alarm.', 'bin', 'you', '😟', 'My invoice!'], ['One spam slips through: a miss.', 'ai', 'you', '🎣', 'You won a prize'], ['Moving the line fixes one kind of mistake and creates more of the other.', 'you', 'ai', '🎚️', 'stricter or looser?']],
  why: 'When someone says "our AI is 99% accurate", ask how many real cases it misses and how many false alarms it raises. Rare problems can hide behind a high number.',
  words: [['False alarm', 'The AI said yes, but the truth was no. Experts call it a false positive.'], ['Miss', 'The AI said no, but the truth was yes. A false negative.'], ['Precision', 'Of everything the AI flagged, the share that was really a problem.'], ['Recall', 'Of all the real problems, the share the AI found.'], ['Threshold', 'The line the score must cross before the AI raises a flag.']],
  try: 'Drag the "decision threshold" slider. Move it right and there are fewer false alarms but more misses. Then make positives very rare and see how a model that always says "no" still looks accurate.',
  check: ['A disease test must not miss sick people. What matters most?', ['Finding as many of the sick as possible (high recall)', 'Never raising a false alarm', 'A high accuracy number, whatever it misses'], 'Here a miss is the costly mistake. A second test can sort out the false alarms.'],
});

})();
