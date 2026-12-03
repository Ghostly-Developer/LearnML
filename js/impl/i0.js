/* Implementation layer for module 0 (AI basics). Kept in plain language on purpose. */
(function () {
LML.addImpl('ai-map', {
  deep: `<h4>What "learning" actually means</h4>
<p>A learning system starts with a set of <b>adjustable settings</b>. In our junk filter, each word has one setting: a running total that leans towards "junk" or "fine". <b>Training</b> means going through marked examples and nudging the settings. <b>Using</b> the model means keeping the settings still and applying them to something new.</p>
<p>Large models work on the same two-phase idea, but with billions of settings and a far more careful way of nudging them.</p>
<h4>What deep learning adds</h4>
<p>In simpler machine learning, a person often decides what the computer should look at: which words, how long the message is, whether there is a link. A deep network takes rawer input and builds its own useful clues, layer by layer. In picture tasks, early layers tend to respond to edges and colours, and later ones to larger shapes. The price is that it usually needs more examples and computing power, and its reasons are harder to read.</p>
<h4>How generating differs from sorting</h4>
<p>A sorter takes something in and gives back a label or a number. A generator produces something piece by piece: a text model repeatedly picks a likely next piece of text. That is why it can write fluent sentences, and also why fluent is not the same as true.</p>
<h4>Which one am I looking at?</h4>
<table><thead><tr><th>Question</th><th>Points towards</th></tr></thead><tbody>
<tr><td>Did a person write every decision?</td><td>Rules</td></tr>
<tr><td>Did it need marked past examples?</td><td>Machine learning</td></tr>
<tr><td>Is the input photos, sound or free text?</td><td>Often deep learning</td></tr>
<tr><td>Is the output newly made content?</td><td>Generative AI</td></tr>
</tbody></table>
<p>These are clues, not laws. Real products usually combine them: a chatbot may be a generative model wrapped in ordinary software, with hand-written safety rules around it.</p>`,
  diagrams: [
    {
      type: 'flow', title: 'The family tree',
      caption: 'Read from left to right: each arrow means "includes". Rules and simpler learning methods are still part of the family and still widely used.',
      cols: [
        [{ id: 'ai', label: 'AI', sub: 'the whole field', kind: 'service' }],
        [{ id: 'rules', label: 'Written rules', sub: 'people write the logic', kind: 'user' }, { id: 'ml', label: 'Machine learning', sub: 'pattern from examples', kind: 'model' }],
        [{ id: 'simple', label: 'Simpler methods', sub: 'counts, trees, lines', kind: 'worker' }, { id: 'dl', label: 'Deep learning', sub: 'many-layer networks', kind: 'model' }],
        [{ id: 'rec', label: 'Recognising', sub: 'faces, speech, objects', kind: 'queue' }, { id: 'gen', label: 'Generative AI', sub: 'writes, draws, speaks', kind: 'store' }],
      ],
      edges: [['ai', 'rules'], ['ai', 'ml'], ['ml', 'simple'], ['ml', 'dl'], ['dl', 'rec'], ['dl', 'gen']],
    },
    {
      type: 'seq', title: 'Learn once, use many times',
      caption: 'The first half happens before you ever see the product. When you use it, it applies what it already picked up.',
      actors: ['People', 'Training', 'Model', 'You'],
      msgs: [
        ['People', 'Training', 'marked examples'],
        ['Training', 'Training', 'nudge settings'],
        ['Training', 'Model', 'finished settings'],
        ['People', 'Model', 'test on unseen cases'],
        ['Model', 'People', 'how often it is right', 'dashed'],
        ['You', 'Model', 'a new message'],
        ['Model', 'You', '"probably junk"', 'dashed'],
        ['Model', 'You', 'an answer, not a promise', 'note'],
      ],
    },
  ],
  steps: [
    'Say what you want out in one sentence: a <b>decision</b>, a <b>number</b>, or <b>new content</b>.',
    'Ask whether a short list of rules would do. If the rules are clear and rarely change, write them and stop.',
    'If the rules are too many or too fuzzy, collect <b>examples with the right answers</b>.',
    'Set some examples aside before training. They are the exam the system has not seen.',
    'Try the simplest learning method first. Move to deep learning for photos, sound or free text, or when simple methods fall short.',
    'Use generative AI when the result must be newly written or drawn, and plan how its output will be checked.',
  ],
  code: [
    {
      title: 'The same job, two ways',
      file: 'junk_two_ways.py',
      desc: 'Plain Python with nothing to install. One function follows a rule a person wrote; the other learns word votes from marked messages.',
      lang: 'python',
      src: `# Rules versus learning, on the same job: spotting junk messages
import re

RULE_WORDS = {"free", "prize"}
SKIP = {"a", "the", "is", "your", "to", "on", "of", "and"}

STUDY = [  # (message, is_junk), marked by a person
    ("Win a free prize today", True),
    ("Team lunch moved to Friday", False),
    ("Urgent: your parcel fee is unpaid", True),
    ("Here are the notes from the meeting", False),
    ("Pay the unpaid fee or lose your parcel", True),
    ("The meeting report is ready", False),
]

def words(text):
    return set(re.findall("[a-z]+", text.lower())) - SKIP

def by_rule(text):
    return bool(words(text) & RULE_WORDS)

def learn(examples):
    votes = {}
    for text, is_junk in examples:
        for word in words(text):
            votes[word] = votes.get(word, 0) + (1 if is_junk else -1)
    return votes

def by_learning(votes, text):
    return sum(votes.get(word, 0) for word in words(text)) > 0

new_message = "Your parcel is waiting, pay the fee"
model = learn(STUDY)
print("rule says junk:   ", by_rule(new_message))        # False
print("learner says junk:", by_learning(model, new_message))  # True`,
      explain: [['4', 'The rule: a person chose these words.'], ['7-14', 'Examples with the right answer attached.'], ['22-27', 'Training: every word collects votes. The returned table is the "model".'], ['29-30', 'Using the model: add up the votes of the words in a new message.'], ['32-35', 'Nobody wrote a rule about parcels, yet the learner catches it.']],
    },
    {
      title: 'A very small writer',
      file: 'tiny_writer.py',
      desc: 'A toy that generates text by remembering which word followed which. It shows the idea of producing new content one piece at a time. It is not deep learning.',
      lang: 'python',
      src: `# A tiny text generator: remember which word follows which
import random

TEXT = [
    "the cat sat on the warm mat",
    "the dog sat on the old rug",
    "the cat chased the small ball",
    "the dog chased the red kite",
]

follows = {}
for sentence in TEXT:
    seq = ["<start>"] + sentence.split() + ["<end>"]
    for now, nxt in zip(seq, seq[1:]):
        follows.setdefault(now, []).append(nxt)

def write(rng, limit=12):
    word, out = "<start>", []
    while len(out) < limit:
        word = rng.choice(follows[word])
        if word == "<end>":
            break
        out.append(word)
    return " ".join(out)

rng = random.Random(2)
for _ in range(3):
    line = write(rng)
    print(line, "(copied)" if line in TEXT else "(new)")
# the warm mat (new)
# the cat chased the cat sat on the small ball (new)
# the cat chased the small ball (copied)`,
      explain: [['11-15', 'Training: for every word, list the words seen right after it. A word seen twice is listed twice, so it is picked more often.'], ['17-24', 'Writing: start, pick a possible next word, repeat until the sentence ends.'], ['26-29', 'It can invent sentences that were never in the text, and they need not make sense.']],
    },
  ],
  pitfalls: [
    ['Calling everything the same thing', 'Saying "the AI" for a rule list and for a chatbot hides how differently they fail. Say which kind you mean.'],
    ['Reaching for the biggest tool', 'A generative model for a fixed calculation is slower, costs more and can be wrong. A rule is better.'],
    ['Trusting fluent output', 'Generated text sounds confident whether or not it is correct. Check anything that matters.'],
    ['Poor examples', 'A learner copies the gaps and unfairness in what it studied. If parcel scams are missing, it will not know them.'],
  ],
  prod: [
    'Write down what the system decides or produces, and who is affected if it is wrong.',
    'Record which parts are written rules and which are learned.',
    'Know where the examples came from and whether you are allowed to use them.',
    'Test on cases the system did not study, including awkward ones.',
    'Give people a way to question or correct a result.',
    'Recheck now and then: the world changes, and learned patterns grow stale.',
  ],
  debug: {
    title: 'The exam that was too easy',
    desc: 'A junk filter reports a wonderful score, but users say it misses a lot. Click the line that makes the score misleading.',
    lang: 'python',
    src: `import random

def exam_score(examples, learn, predict):
    examples = examples[:]
    random.shuffle(examples)
    cut = int(len(examples) * 0.8)
    study = examples[:cut]          # shown to the learner
    hidden = examples[cut:]         # kept back for the exam

    model = learn(study)

    questions = study
    right = 0
    for text, answer in questions:
        if predict(model, text) == answer:
            right += 1
    return right / len(questions)`,
    bad: 12,
    why: 'The exam uses the messages the learner already studied. It should be <code>questions = hidden</code>. Only unseen cases show whether it learned a pattern or just remembered.',
    hint: 'Which messages should the learner never have seen before the exam?',
  },
});

LML.addImpl('ai-history', {
  deep: `<h4>Why did the favourite method keep changing?</h4>
<p>Each approach has a limit, and each limit set up the next wave.</p>
<ul>
<li><b>Search</b> is dependable when the rules of the world are clear, as in board games. Its trouble is growth: every extra step multiplies the number of possibilities. So practical programs cannot look at everything and need good ways to skip the unpromising paths.</li>
<li><b>Written rules</b> are easy to read and check. Their trouble is upkeep: the world is full of exceptions, and hundreds of rules start to interfere with each other. The program also fails badly on cases nobody thought of.</li>
<li><b>Learning</b> moves the work from writing rules to collecting examples. Its trouble is that it needs good data, and what it picked up can be hard to inspect.</li>
</ul>
<h4>Why neural networks had to wait</h4>
<p>Many core ideas are old: a learning "neuron" from the 1950s, and a well-known method for training layered networks from 1986. What was missing for large tasks was enough labelled data and enough computing power. The web supplied data, and graphics chips, built for games, turned out to be very good at the arithmetic.</p>
<h4>Why language models were a further step</h4>
<p>Text does not need a person to label it: the next word is already there to be predicted. The transformer design of 2017 could be trained efficiently on many chips at once, so models and training text could grow very large.</p>
<h4>A word of caution</h4>
<p>Histories are tidier than events. Learning, search and rules have been studied side by side all along, and dates such as the start and end of a "winter" are approximate. Modern systems often mix all three: AlphaGo used learned networks <i>and</i> search.</p>`,
  diagrams: [
    {
      type: 'flow', title: 'Waves of ideas',
      caption: 'Read left to right. Each wave added a tool to the box; the older tools did not disappear and are still used inside newer systems.',
      cols: [
        [{ id: 'q', label: 'The question', sub: '1950s: can machines think?', kind: 'user' }],
        [{ id: 'r', label: 'Rules and search', sub: 'people write the logic', kind: 'service' }],
        [{ id: 'l', label: 'Learning from data', sub: 'examples shape settings', kind: 'worker' }],
        [{ id: 'd', label: 'Deep learning', sub: 'surges around 2012', kind: 'model' }],
        [{ id: 'g', label: 'Language models', sub: 'transformer, chatbots', kind: 'store' }],
      ],
      edges: [['q', 'r'], ['r', 'l'], ['l', 'd', 'more data'], ['d', 'g', 'text']],
    },
    {
      type: 'seq', title: 'How three players choose a move',
      caption: 'The same question, "how many stones should I take?", answered in three ways. Only the learner needs practice beforehand.',
      actors: ['Game', 'Rules', 'Search', 'Learner'],
      msgs: [
        ['Game', 'Rules', '6 stones left'],
        ['Rules', 'Game', 'cannot take all: take 1', 'dashed'],
        ['Game', 'Search', '6 stones left'],
        ['Search', 'Search', 'try every future'],
        ['Search', 'Game', 'take 2', 'dashed'],
        ['Game', 'Learner', 'practice games'],
        ['Learner', 'Learner', 'move beads'],
        ['Game', 'Learner', '6 stones left'],
        ['Learner', 'Game', 'usual favourite', 'dashed'],
      ],
    },
  ],
  steps: [
    'Write down the rules of a tiny game, here: take 1, 2 or 3 stones, and the last stone wins.',
    'Make a <b>rule player</b>: one or two sentences of advice turned into code.',
    'Make a <b>search player</b>: for every possible move, ask what the other side can then do, until the game ends.',
    'Count how many positions the search visits as the pile grows. This is the growth problem.',
    'Make a <b>learning player</b>: one box of beads per pile size. After each game, add beads to the winner\'s choices and remove some from the loser\'s.',
    'Compare the three on the same positions, and note which one you can explain most easily.',
  ],
  code: [
    {
      title: 'Rules and search',
      file: 'stones_search.py',
      desc: 'Plain Python. One player follows advice; the other examines every possible future and counts how many positions that took.',
      lang: 'python',
      src: `# The stone game: take 1, 2 or 3 stones; whoever takes the last one wins

def rule_player(stones):
    return stones if stones <= 3 else 1      # advice written by a person

def search_player(stones, seen):
    """Return a winning number to take, or 0 if every move loses."""
    seen[0] += 1                             # count positions examined
    winning = 0
    for take in (1, 2, 3):
        if take <= stones:
            reply = search_player(stones - take, seen)
            if reply == 0 and not winning:   # the opponent has no good answer
                winning = take
    return winning

for stones in (6, 11, 21):
    seen = [0]
    move = search_player(stones, seen)
    print(stones, "stones: rule takes", rule_player(stones),
          "| search takes", move, "after", seen[0], "positions")
# 6 stones: rule takes 1 | search takes 2 after 52 positions
# 11 stones: rule takes 1 | search takes 3 after 1104 positions
# 21 stones: rule takes 1 | search takes 1 after 489396 positions`,
      explain: [['3-4', 'A rule: quick, readable and often wrong.'], ['6-15', 'Search: try each move, then let the opponent try each reply, all the way to the end.'], ['17-24', 'Adding stones makes the work grow very quickly.']],
    },
    {
      title: 'A player that learns from practice',
      file: 'bead_boxes.py',
      desc: 'Inspired by the matchbox machine Donald Michie built in 1961 for noughts and crosses, here applied to the stone game. Nobody tells it a strategy.',
      lang: 'python',
      src: `import random

def new_boxes(biggest):
    # one box per pile size: {number to take: number of beads}
    return {s: {t: 3 for t in (1, 2, 3) if t <= s} for s in range(1, biggest + 1)}

def draw(box, rng):
    return rng.choices(list(box), weights=list(box.values()))[0]

def practise(boxes, games, rng):
    for _ in range(games):
        stones, player, used = rng.randint(1, max(boxes)), 0, ([], [])
        while stones > 0:
            take = draw(boxes[stones], rng)
            used[player].append((stones, take))
            stones -= take
            player = 1 - player
        winner = 1 - player                  # whoever moved last
        for stones, take in used[winner]:
            boxes[stones][take] += 3
        for stones, take in used[1 - winner]:
            boxes[stones][take] = max(1, boxes[stones][take] - 1)

def perfect(boxes):
    spots = [s for s in boxes if s % 4]      # positions that can be won
    good = sum(max(boxes[s], key=boxes[s].get) == s % 4 for s in spots)
    return f"{good} of {len(spots)}"

rng = random.Random(1)
boxes = new_boxes(11)
print("before:", perfect(boxes))
practise(boxes, 2000, rng)
print("after: ", perfect(boxes))
# before: 3 of 9
# after:  9 of 9`,
      explain: [['3-5', 'At the start every choice is equally likely.'], ['10-17', 'Play one game against itself, remembering the choices of both sides.'], ['18-22', 'Reward the winner\'s choices and discourage the loser\'s. This is the whole of the learning.'], ['24-27', 'Check: in how many winnable positions is the favourite move the right one? The right move leaves a multiple of four.']],
    },
  ],
  pitfalls: [
    ['Thinking AI began with chatbots', 'The field is decades old, and older methods run many everyday systems.'],
    ['Assuming newer always wins', 'For a small, clear problem, search or rules can be exact where a learned system is only usually right.'],
    ['Believing every forecast', 'Confident predictions about what machines would soon do have been wrong before. Look for demonstrated results.'],
    ['Reading a single win too widely', 'A machine that beats a champion at one game has shown skill at that game, not general intelligence.'],
  ],
  prod: [
    'Before adopting a new method, state what the current simpler one gets wrong.',
    'Ask for results on your own kind of cases, not only on public demonstrations.',
    'Keep rules for things that must always happen, such as legal limits.',
    'Budget for upkeep: rules need editing and learned models need fresh data.',
    'Plan what happens when the system is wrong, whichever kind it is.',
  ],
  debug: {
    title: 'The player that learns to lose',
    desc: 'Even after thousands of practice games this stone-game learner plays badly. Click the line that is wrong.',
    lang: 'python',
    src: `def play_and_learn(boxes, stones, draw, rng):
    player = 0
    used = ([], [])
    while stones > 0:
        take = draw(boxes[stones], rng)
        used[player].append((stones, take))
        stones -= take
        player = 1 - player
    # whoever took the last stone has won
    winner = player
    for pile, take in used[winner]:
        boxes[pile][take] += 3
    for pile, take in used[1 - winner]:
        boxes[pile][take] = max(1, boxes[pile][take] - 1)`,
    bad: 10,
    why: 'The turn has already passed to the other side when the loop ends, so <code>player</code> is the loser. It must be <code>winner = 1 - player</code>. As written, the learner rewards exactly the moves that lost.',
    hint: 'Look at what happens to "player" straight after the last stone is taken.',
  },
});
})();
