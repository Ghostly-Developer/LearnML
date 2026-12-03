/* Plain-English layer: module 0, AI basics */
(function () {
const S = LML.addSimple;

S('ai-map', {
  hook: '"AI" is a big family name. <b>Machine learning, deep learning and generative AI are members of that family</b>, each one more specialised.',
  like: ['🪆', 'Nesting dolls. The biggest doll is AI. Open it and you find machine learning. Inside that is deep learning, and today\'s generative AI is built from it.'],
  cast: [['ai', '🧩', 'AI'], ['rules', '📋', 'Rules'], ['ml', '📈', 'Machine learning'], ['dl', '🧠', 'Deep learning'], ['gen', '🎨', 'Generative AI']],
  story: [
    ['AI is the whole family: computers doing tasks that seem to need intelligence.', 'ai', 'ai', '💡', 'seems clever'],
    ['Some AI just follows rules that people wrote down.', 'ai', 'rules', '✍️', 'if this, do that'],
    ['Machine learning is different: it works out the pattern from examples.', 'ai', 'ml', '🗂️', 'learn from these'],
    ['Deep learning is machine learning with many layers. It copes well with photos, sound and language.', 'ml', 'dl', '📷', 'that is a face'],
    ['Generative AI goes one step further in what it produces: it makes new things.', 'dl', 'gen', '🆕', 'here is a new picture'],
  ],
  why: 'When something is sold as "AI", knowing the family members helps you ask the right questions: did people write its rules, or did it learn them, and from what?',
  words: [['Artificial intelligence (AI)', 'Computers doing tasks that seem to need intelligence.'], ['Machine learning', 'Learning a pattern from examples instead of being given rules.'], ['Deep learning', 'Machine learning that uses many-layered networks of simple adjustable units.'], ['Generative AI', 'AI that creates new text, pictures, sound or video.'], ['Model', 'What you get after training: the part that is used on new cases.']],
  try: 'Open <b>The map</b> and click each example to see which box lights up. Then open <b>Rules or learning</b> and move the slider to give the learner more examples. Finally, in <b>Make something new</b>, press the button to see a tiny writer invent sentences.',
  check: ['Which one is inside which?', ['Deep learning is a kind of machine learning, and machine learning is a kind of AI', 'AI is a kind of deep learning', 'They are all completely unrelated'], 'Like nesting dolls: AI is the biggest.'],
});

S('ai-history', {
  hook: 'AI is <b>older than the home computer</b>. First people wrote the rules; later, computers learned more and more from examples.',
  like: ['🧳', 'Like travel: first you follow written directions, then you try many roads on a map, and finally you learn the town by moving around in it for a long time.'],
  cast: [['people', '🧑‍🔬', 'People'], ['rules', '📋', 'Rules'], ['search', '🔎', 'Search'], ['learn', '🧠', 'Networks'], ['chat', '💬', 'Chatbots']],
  story: [
    ['In the 1950s, researchers ask: can machines think? The field gets the name "artificial intelligence".', 'people', 'people', '❓', 'can it think?'],
    ['Early programs follow rules that people type in.', 'people', 'rules', '✍️', 'if this, then that'],
    ['Others search through huge numbers of possible moves. In 1997 a computer beats the world chess champion.', 'rules', 'search', '♟️', 'checkmate'],
    ['Hopes and disappointments take turns. Slowly, learning from examples grows, and around 2012 deep networks surge ahead.', 'search', 'learn', '🖼️', 'I learned it'],
    ['Huge networks trained on text lead to chatbots that millions of people can use.', 'learn', 'chat', '📚', 'Hello!'],
  ],
  why: 'Knowing the story helps you stay calm about big promises: AI has had real breakthroughs, and also real let-downs.',
  words: [['Rules', 'Instructions a person writes in advance.'], ['Search', 'Trying many possible moves to find a good one.'], ['Neural network', 'Many simple adjustable units, connected in layers, that learn from examples.'], ['AI winter', 'A time when interest and money for AI dried up.'], ['Large language model', 'A very large network trained on lots of text, used to read and write language.']],
  try: 'In <b>Timeline</b>, tap a year or drag the slider. In <b>Three kinds of player</b>, take 1, 2 or 3 stones and try to take the last one. Switch opponents, and give the Learner some practice games.',
  check: ['What changed most over the history of AI?', ['More and more of the know-how now comes from examples instead of hand-written rules', 'Computers stopped needing electricity', 'People stopped being involved at all'], 'People still choose the data, the goals and the checks, but fewer rules are typed in by hand.'],
});
})();
