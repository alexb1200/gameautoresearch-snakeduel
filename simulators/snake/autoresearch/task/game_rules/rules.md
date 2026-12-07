# Rules

These are the rules of `reference/engine.py`, in the order its `step` applies them.

## Setup

1. Two distinct start cells are drawn uniformly from the 100 cells with the game's seeded random
   generator. Snake 0 gets the first, snake 1 the second. Each snake is one cell long.
2. Apples are added one at a time, each on a cell drawn uniformly from the free cells (no living snake
   body, no apple), until there are 5.

## One round

Both living snakes choose a move at the same time. Then:

1. Each snake's new head is its head moved one cell. If the new head is on an apple, the snake ate:
   its new body is the new head followed by its whole old body. Otherwise the new body is the new head
   followed by the old body without its last cell (the tail moves away).
2. Deaths are judged on the new bodies, for each snake:
   - `wall`: the new head is off the board.
   - `self`: the new head is on another cell of its own new body.
   - `head_on`: the new head is on the other snake's new head. Both snakes die.
   - `body`: the new head is on a non-head cell of the other snake's new body.
   Because bodies are compared after the move, a tail cell that moves away this round is safe to enter,
   unless its snake just ate (then the tail stays). Two snakes that swap cells run into each other's
   neck and both die (`body`). A snake of length 2 may move onto its own tail cell, which moves away.
3. Each snake's body becomes its new body. A snake that died is marked dead. A snake that lived and ate
   scores one point and its apple is removed. A dead snake scores nothing for the round it died in,
   and an apple under a dead head stays on the board.
4. The round counter goes up by one. Apples are added on free cells (as in setup) until there are 5
   again, or no free cell is left.
5. The end is checked, in this order:
   - a snake has 50 or more points: the game ends (`apple_target`), more points wins;
   - both snakes are dead: the game ends (`both_dead`), more points wins;
   - one snake is dead: the game ends (`opponent_dead`), the living snake wins whatever the points;
   - 100 rounds have been played: the game ends (`max_rounds`), more points wins.
   Equal points is a draw wherever points decide.

## Apples and randomness

Apple positions are the only randomness after setup. Each game draws them from its own seeded
generator, so a game is fully determined by its seed and both players' moves. The batched engine
draws from its own generator, so its games are not the tournament's games for the same seed number,
but they follow the same distribution of starts and apples.
