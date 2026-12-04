/* Plain-English layer: classic machine learning (trees) */
(function () {
'use strict';

LML.addSimple('decision-trees', {
  hook: 'A computer can learn a <b>game of twenty questions</b> from past examples, then use it to make a guess about a new case.',
  like: ['🩺', 'A nurse on a help line works down a chart: "Fever? Yes. For more than three days? No. Then rest and call back." A decision tree is a chart like that, written by the computer from old records.'],
  cast: [['data', '🗂️', 'Past cases'], ['tree', '🌳', 'One tree'], ['woods', '🌲', 'Many trees'], ['you', '🧑', 'New case']],
  story: [
    ['The computer looks at old cases where the right answer is already known.', 'data', 'tree', '📋', 'who paid back a loan?'],
    ['It finds the one question that best separates the answers, then asks more questions under each branch.', 'tree', 'tree', '❓', 'missed a payment?'],
    ['Left unchecked, one tree invents silly questions just to explain every oddity in the old cases.', 'tree', 'tree', '🙃', 'born on a Tuesday?'],
    ['So we grow many trees, each from a slightly different shuffle of the cases.', 'data', 'woods', '🎲', 'each sees a different mix'],
    ['A new case arrives and every tree gives its answer.', 'you', 'woods', '🙋', 'what about me?'],
    ['The majority wins. The odd mistakes of single trees tend to cancel out.', 'woods', 'you', '🗳️', '82 of 100 say yes'],
  ],
  why: 'Methods like this often sit behind loan checks, fraud alerts and "customers likely to leave" lists. A small tree can be read and questioned; a big group of trees is harder to explain.',
  words: [
    ['Decision tree', 'A chart of yes/no questions that ends in an answer.'],
    ['Split', 'One question that divides the examples into two groups.'],
    ['Random forest', 'Many different trees that vote on the answer.'],
    ['Memorising', 'Learning the old examples by heart, including their mistakes, and then doing badly on new ones.'],
  ],
  try: 'Open the "One split" tab and drag the line until the left side is mostly circles and the right side mostly squares. Then open "Random forest" and slide the number of trees from 1 up to 101: watch the ragged edges become smoother.',
  check: ['Why use many trees instead of one?', ['Their separate mistakes tend to cancel out when they vote', 'One tree cannot ask more than one question', 'Many trees need no past examples'], 'Trees that differ make different mistakes, so the group is steadier than any one of them.'],
});
})();
