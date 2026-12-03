/* Plain-English layer: reinforcement learning */
(function () {
'use strict';

LML.addSimple('rl-basics', {
  hook: 'Some computers learn the way you learn a new video game: <b>try something, see what happens, and do more of what paid off</b>.',
  like: ['🐶', 'Teaching a dog to sit. You cannot explain it in words. The dog tries things, gets a treat for the right one, and does that more often.'],
  cast: [['ai', '🤖', 'Learner'], ['world', '🗺️', 'The world'], ['snack', '🍪', 'Small treat'], ['gold', '🏆', 'Big prize']],
  story: [
    ['The learner starts out knowing nothing, so it moves around at random.', 'ai', 'world', '🚶', 'which way?'],
    ['The world answers each move with a new situation and sometimes a reward.', 'world', 'ai', '📨', 'you are here, +0'],
    ['It stumbles on a small treat nearby.', 'ai', 'snack', '🍪', 'yum, +1'],
    ['If it only repeats what worked, it goes back to that treat for ever.', 'snack', 'ai', '🔁', 'same again'],
    ['If it sometimes tries something new, one day it finds a much bigger prize further away.', 'ai', 'gold', '🧭', '+10!'],
    ['It now remembers which moves lead there, one step at a time, starting from the end.', 'gold', 'ai', '🧠', 'this way is better'],
  ],
  why: 'The same idea helps train game players, robots and chatbots. It also warns us: a learner chases exactly the reward you give it, even if that is not what you meant.',
  words: [
    ['Agent', 'The learner that makes the decisions.'],
    ['Environment', 'The world the learner acts in, which answers each action.'],
    ['Reward', 'A score that says how good the result was.'],
    ['Exploring', 'Trying something new instead of the best thing known so far.'],
  ],
  try: 'Open "You are the agent" and use the four buttons to find what is hidden behind the question marks. Then open "Watch it learn": move "Training episodes" to the far right, then turn "Exploration" up from 0.10 to 0.50 and see which prize the learner ends up going for.',
  check: ['A learner keeps going back for a small treat and never finds the big prize. What would help?', ['Sometimes trying a different move on purpose', 'Never trying anything new', 'Taking away every reward'], 'It cannot learn the value of places it never visits.'],
});
})();
