# How the published Darkboard algorithms map to this bot

This is an independent reconstruction for Wild 16, Cincinnati and Berkeley.
The publications describe successive players and competing experiments.
Version 1.4.0 combined Approach C with positional features from the first
player and the subsequent priority planner. The original Java program, private ICC
training games, exact opening book and complete tuning parameters were
unavailable.

## Reading guide

| Publication | Implementation and checks |
| --- | --- |
| [A Program to Play Kriegspiel](https://doi.org/10.3233/ICG-2007-30102) and [Representing Kriegspiel States with Metapositions](https://ijcai.org/proceedings/2007/0394.pdf), 2007, especially §§3–4 of the latter | [Metaposition](../src/darkboard_mcts/metaposition.py) evaluates material, pawn progress, control, files, king pressure and information from the age of observations. [Tests](../tests/test_metaposition.py) exercise projected captures and information from an accepted ray. |
| [Monte Carlo Tree Search Techniques in the Game of Kriegspiel](https://ijcai.org/proceedings/2009/0086.pdf), §4 | [Response model](../src/darkboard_mcts/mcts.py) uses the paper's first-retaliation, checking-piece and background capture rates. [Tests](../tests/test_mcts.py) check the arithmetic directly. |
| [Monte Carlo tree search in Kriegspiel](https://ics.uci.edu/~dechter/courses/ics-295/fall-2019/papers/2010-mtc-aij.pdf), 2010, §§5.2–5.3 and Figures 8–9 | [Referee evidence](../src/darkboard_mcts/evidence.py), [move probabilities](../src/darkboard_mcts/outcome_model.py), [search](../src/darkboard_mcts/mcts.py) and [exchange evaluation](../src/darkboard_mcts/quiescence.py). Tests cover both colors, partial blockers, directional checks, promotions, castling, en passant and private retries. |
| [Favini's dissertation](https://amsdottorato.unibo.it/id/eprint/2403/1/favini_gianpiero_tesi.pdf), chapters 4–8 | [Lone-king search](../src/darkboard_mcts/king_endgame.py) uses a set of possible king locations and the least favorable observable outcome. [Tests](../tests/test_king_endgame.py) compare bitboard transitions against independent legal move enumeration. |
| [Priority Level Planning in Kriegspiel](https://dl.ifip.org/db/conf/iwec/icec2012/CiancariniG12.pdf) and [Gasparro's thesis](https://www.cs.unibo.it/cianca/wwwpages/chesssite/gasparro.pdf), 2012, chapter 5 and appendices B–C | [Planner](../src/darkboard_mcts/planning.py) prioritizes responses to checks and tactics, then compares formations. [Tests](../tests/test_planning.py) include the published move 27 choice of Qd2–f2. |

## One search iteration

The root contains only distinct attempts supplied by the API. A new action
partitions its outcome into rejection, quiet move, pawn capture and other
capture. Each accepted class can also give check. A diagonal pawn attempt
uses target occupancy when estimating acceptance. Once accepted it captures
with certainty.

For each legal branch, estimate the probability of losing each exposed man.
The 2009 rates are 99% for first retaliation, 30% for taking a checker and
10% for a general capture. The first two require a possible attacker. After
a priority response fails, the ordinary capture budget is distributed across
other targets in proportion to their expected attackers. Later exchanges
use the revised 2010 control model. The static exchange considers up to
three friendly recaptures and can decline a losing swap.

The fresh action value is the sum over own messages of their probability
times the immediate gain plus the expected reply. A rejection stays on
the same turn, removes the failed attempt and gives the opponent no move.
On later visits UCT picks an action, then the two message distributions
select where to grow the tree. The child uses updated occupation maps and
our projected pieces. The search generates no specific hidden enemy move.
The best explored child replaces that branch's static recovery. The
parent recomputes its expectation, preserving the weight of rare outcomes.

For example, a 2% chance to take a generic piece worth 360 contributes
7.2 centipawns before reply costs when acceptance is certain. A single
favorable sample cannot turn that contribution into 360.

## Local extensions in 1.5.0

The [paired match study](../benchmarks/paired-1.5.0) motivated these
changes. Their weights are local choices. The published Approach C reply
rates and the specialized lone-king search are unchanged.

- `strategy.py` counts different pawn capture routes. If every remaining
  route must work to satisfy the announced count, the bot treats them as
  certain captures. When only one capture exists, a target that another
  unpinned pawn could also take can be ruled out. The latter deduction
  skips checks and the possible en passant rank. A rejected promotion also
  covers the other promotion choices on that route.
- Reconstruct up to 24 opposing turns by undoing our reversible moves
  on our visible board. Stop at a capture, a friendly pawn move, castling
  or incomplete history. Discount a repeated move from the same friendly
  position and remember failed probes for up to three opposing turns.
  Identical friendly positions need not have identical opposing pieces.
  On recurring checks, favor a king step that worked at least three
  times from the same friendly position against the same direction. A new
  capture or pawn hint disables that preference. All remaining API
  attempts stay available.
- The root considers how easily a king could take an undefended rook or
  queen, and the cost of a pawn attack even when the major piece has
  support. It values answering a recent capture, leaving an announced
  line of check and bringing the king toward a pawn or the opposing king
  in sparse endings.
- The decision adjustment enters each root outcome once, including the
  retry branch. The static fallback uses it as well. It is reconstructed
  from the viewer's scoresheet, so a restart needs no new snapshot fields.

## Berkeley queen exchanges in 1.6.1

The 2010 paper (§§5.1–5.2) explains how separate occupancy maps can
underestimate protection and uses a high retaliation rate for the first
capture in an exchange. A local extension applies that caution when an
unsupported queen takes back on the last announced square in Berkeley.
As in the Cincinnati safeguard, skip check evasions and endings with three
or fewer estimated enemy non-kings. Count support after vacating the source.

Let `p` be the pawn share conditional on capturing and `c` the usual
control-based chance of losing the queen. With a possible attacker, use
`c + p × max(0, 0.99 − c)`. This local heuristic blends the 2009
first-retaliation rate with the 2010 continuation estimate.
With no modeled attacker the risk remains zero.

The [search](../src/darkboard_mcts/mcts.py) assigns this probability to
one reply on the combined capture branch. The other replies share the
remaining probability. No continuation learns the hidden victim class.
The static fallback charges the extra expected loss once, weighted by the
chance of a legal capture. [Tests](../tests/test_variant_beliefs.py) check
the arithmetic, the choice of move and the boundaries of the adjustment.

## Wild 16 pawn tries in 1.6.2

In [the 2007 metaposition paper](https://ijcai.org/proceedings/2007/0394.pdf)
§3.1, Darkboard considers whether the opponent can take the newly moved
man with a pawn. Wild 16 announces the count of legal pawn tries. Even a
quiet move can therefore give the opponent a useful clue. Sharing the
ordinary 10% capture budget across every exposed man understated this risk.

After a quiet, nonchecking move, clear the successful path on the
temporary occupancy maps. Let `a` and `b` be the remaining pawn probabilities
on the two squares from which a pawn could take the mover. Use zero for
an off-board square. Assuming independent origins gives a probability
`1 − (1 − a)(1 − b)` of at least one route. Multiply by 0.99 to estimate
a prompt pawn reply. Reusing the 2009 first-retaliation rate here is a
local precaution. The papers do not specify this rate for quiet pawn
offers. Hidden pins and competing tries can make the estimate too high.
This calculation covers direct attacks on the landing square only.

The ordinary 10% capture model operates on the remaining probability.
An ordinary capture and a pawn try taking the same man lead to a single
observable reply. The [exchange calculation](../src/darkboard_mcts/quiescence.py)
weights the first capturer's value by the two contributions. The search
can explore one continuation without learning the attacker's type. As in
[the 2010 paper](https://ics.uci.edu/~dechter/courses/ics-295/fall-2019/papers/2010-mtc-aij.pdf)
§§5.2–5.3, the leaf integrates the reply probabilities before further
search. For this quiet branch the explicit exchange replaces the static
rook or queen pawn-exposure cost. The fallback keeps its existing score.

[Tests](../tests/test_mcts.py) cover both colors, two possible origins,
a path proved clear by acceptance, recapture value, and the unchanged
check, capture, Cincinnati and Berkeley response rules.

## Cincinnati pawn-capture priorities in 1.6.3

In [Ciancarini and Gasparro (2012), §4 and Figure 2](https://dl.ifip.org/db/conf/iwec/icec2012/CiancariniG12.pdf),
a referee message can identify a short-term priority before the planner
filters candidates for long-term goals. A Cincinnati “yes” guarantees
at least one legal pawn capture but reveals neither the target nor the
number of routes. The previous 25-centipawn window could discard every
such route before the planner considered it.

The [planner](../src/darkboard_mcts/planning.py) still handles evasions
first and respects an existing likely capture, recapture or check.
When the answer is positive, it can now promote a pawn try from outside
the formation shortlist. It considers only scored API attempts and skips
rejected routes, including sibling promotion choices. When comparing
against a straight promotion, only a capturing promotion with a better
tactical estimate can displace it.

The ranking formula is a local adaptation. It uses the capture and check
rewards already weighted by acceptance and subtracts the expected refusal
cost. Add the probability of acceptance times the material gained by
promotion, then subtract the expected loss of the moved man. The latter
uses the same acceptance probability, the value after promotion and
the estimated enemy control capped at one, following the occupancy maps
in [Ciancarini and Favini (2010), §5.2](https://ics.uci.edu/~dechter/courses/ics-295/fall-2019/papers/2010-mtc-aij.pdf).
This is a short-term estimate. It may spend extra retries on uncertain
targets. The planner changes only the order of attempts and adds nothing
to the Approach C values. Checkpoints and the static fallback are unchanged.

[Tests](../tests/test_planning.py) cover both colors, risk and retry
costs, promotion choices, checks, competing tactical goals and variants
without a Cincinnati signal.

## Berkeley promotion captures in 1.6.4

Berkeley gives no pawn hint. A diagonal promotion, if accepted, takes a
non-pawn because an opposing pawn cannot stay on its back rank. A straight
promotion can leave the new queen beside an enemy rook or queen. The
[planner](../src/darkboard_mcts/planning.py) now considers a capture before
committing to that push. This is a local extension of the short-term
capture goals in [Ciancarini and Gasparro (2012), §4](https://dl.ifip.org/db/conf/iwec/icec2012/CiancariniG12.pdf).

Only a planned straight queen promotion outside check triggers this
priority. Compare scored queen promotions by the same pawn with positive
estimated legality. Skip recent failed routes. On each diagonal, project
the accepted move and compare the expected number of attackers using
[Ciancarini and Favini (2010), §5.2](https://ics.uci.edu/~dechter/courses/ics-295/fall-2019/papers/2010-mtc-aij.pdf).
Use the uncapped count so that two heavily attacked squares can still
be distinguished. Prefer fewer attackers and keep search order on a tie.

The first-attempt limit is local. A refusal costs clock time and is
announced to the opponent. After any refusal, the normal search reranks
all remaining attempts. It can still choose another promotion. A capture
can also exchange the new queen when a straight promotion would have
survived. The heuristic changes only the order of attempts and leaves
the search values and the fallback intact.

[Planner tests](../tests/test_planning.py) cover retries, ties, checks
and the ruleset boundary. [Referee tests](../tests/test_variant_beliefs.py)
exercise both colors from synthetic openings.

## Wild 16 pawn capture priorities in 1.6.5

[Ciancarini and Gasparro (2012), §4](https://dl.ifip.org/db/conf/iwec/icec2012/CiancariniG12.pdf)
use an announced pawn try to identify a short-term goal before comparing
formations. In Wild 16 a positive count guarantees a legal pawn capture.
When many diagonals are possible, each can look improbable enough to fall
outside the 25-centipawn shortlist. The [planner](../src/darkboard_mcts/planning.py)
now considers scored pawn tries across the full search order.

The route comparison is a local adaptation. Use the same capture,
check, refusal and exposure estimates as in the Cincinnati planner.
A refusal in Wild 16 is private and leaves the player on move. When
choosing between a quiet move and an announced pawn capture, use the
refusal cost to rank the routes even if all estimates are negative.
This can spend more time on retries and can leave another piece exposed.
In 1.6.5 Cincinnati still required a positive estimate because its refusals were public.

Check evasions come first. Keep an existing likely capture, recapture
or check. A capturing promotion can replace a straight promotion only
if its tactical estimate is positive and higher. Skip refused routes,
including other promotion choices on the same diagonal, and targets
excluded by the [count deductions](#local-extensions-in-150).
After a refusal, search again from the updated player view.
[Tests](../tests/test_planning.py) cover both colors, private retries,
shared targets and the distinction between count and yes/no hints.

## Cincinnati retries in 1.6.6

[Ciancarini and Gasparro (2012), §4](https://dl.ifip.org/db/conf/iwec/icec2012/CiancariniG12.pdf)
identify a pawn announcement as a short-term goal. A Cincinnati “yes”
guarantees at least one legal pawn capture. A refusal rules out that route
and leaves the position unchanged. The guarantee still holds, even when
several other diagonals are possible and each has a low estimated chance
of working.

The [planner](../src/darkboard_mcts/planning.py) now uses the
[1.6.3 estimate](#cincinnati-pawn-capture-priorities-in-163) to order
eligible routes even when every estimate is nonpositive. This is a local
choice. For example, if two tries score −33 and −45 centipawns after
refusal costs, try the first before committing to a quiet move. After a
refusal, search again using the revised occupancy maps. Only scored
attempts with a possible capture and positive estimated legality qualify.
A capturing promotion can displace a straight promotion only if its
estimate is higher and positive. Check evasions and other tactical
priorities come first.

Cincinnati announces a refusal without disclosing the route. More probes
cost time and can help an opponent infer what the player is trying to do.
Choosing a pawn capture can also leave another piece exposed.
[Planner tests](../tests/test_planning.py) cover negative estimates and
tied or missing scores. The [referee tests](../tests/test_variant_beliefs.py)
give White identical observations after two different Black replies and
exercise the retry on the same turn.

## Berkeley major piece safety in 1.6.7

[Ciancarini and Favini (2010), §5.2](https://ics.uci.edu/~dechter/courses/ics-295/fall-2019/papers/2010-mtc-aij.pdf)
use control of the destination to estimate whether a king step will
succeed. A refused step to an adjacent square provides evidence of
enemy control there. In Berkeley the type of a captured enemy piece
remains hidden, so the material estimate can miss an attacker.

The [planner](../src/darkboard_mcts/planning.py) uses that evidence
as a local tie-breaker. It reads the player's own refused king steps
over the last three opposing turns, with the same
[history boundaries](#local-extensions-in-150) as the king's safety
estimate. On a quiet queen or rook move to one of those squares, look
for another destination for that piece in the existing shortlist.
The shortlist contains at most three moves within 25 centipawns of
the best backed score, each with at least a 50% estimated chance of
being legal. Take the first alternative without a recent king refusal
that preserves any friendly support. Count support after vacating
the source. This comparison also applies when no pawns remain.

The opponent can move between turns. A recent refusal neither identifies
the attacker nor proves that a threat persists. Keep the original
destination available on a retry. Check evasions, urgent tactical
responses and likely checks or captures come first. The search values
and static fallback are unchanged. [Tests](../tests/test_planning.py)
cover both colors, expiring evidence, support, the score cutoff and
deadline handling.

## Wild 16 mating nets in 1.6.8

[Favini’s dissertation, §4.5.4](https://amsdottorato.unibo.it/id/eprint/2403/1/favini_gianpiero_tesi.pdf)
describes looking for kings with no neighboring escape squares when
at most two other enemy men remain. The [lone-king search](../src/darkboard_mcts/king_endgame.py)
already distinguishes mate from stalemate against a confirmed bare king.
With another man left, that search cannot know the opponent’s replies.

The [planner](../src/darkboard_mcts/planning.py) applies a narrower
local heuristic in Wild 16. It requires two opposing men remaining and
seven announced pawn captures. The last man besides the king might
still be a pawn. Promotions are hidden, so the count cannot prove this.
A pawn estimate can accumulate on its seventh rank even after it
has promoted. Require more than half a pawn of estimated occupancy
farther from promotion. This is a local guard against treating a
promoted piece as immobile. It can also skip a real mating chance.

Check responses, announced pawn tries and existing promotion priorities
come first. Skip the heuristic immediately after an opponent capture.

Consider scored queen and rook moves with at least a 50% estimated
chance of acceptance and at least a 50% estimated chance of check.
Project the move on the friendly board. Exclude estimated king squares
on the move’s path or occupied by a friendly man. For every other
square with positive king probability, test whether any neighboring
square escapes friendly control. A possible king capture of a queen
or rook, or an immobile king outside check, rules out this priority.

Prefer the move with the largest total estimated king probability
on checked squares with no escape. Keep the search order on ties
and when the total is zero. No attempt is removed. Another enemy
man could block an attack, capture the checker or otherwise prevent
mate. A zero in the king map can also hide a genuine possibility.
[Geometry tests](../tests/test_king_endgame.py) cover stalemate and
exposed rooks. [Planner tests](../tests/test_planning.py) compare
both colors with independent legal replies and exercise the score,
referee and deadline boundaries.

## Cincinnati contact checks in 1.6.9

[Favini’s dissertation, §§4.5.2 and 4.5.4](https://amsdottorato.unibo.it/id/eprint/2403/1/favini_gianpiero_tesi.pdf)
describes king confinement and the search for kings without escapes in
sparse endings. [Ciancarini and Gasparro, §4](https://dl.ifip.org/db/conf/iwec/icec2012/CiancariniG12.pdf)
give immediate tactical goals priority over longer plans. The following
Cincinnati rule is a local extension to positions with other men still
on the board.

Consider two checks by the same queen or rook. A check from the square
next to the enemy king leaves no room to interpose. A friendly defender
also prevents the king from taking the checker, provided its line is clear.
For example, with White’s king on c6 and queen on b6, and the opposing
king on a8, Qa6+ leaves b8 open. Qb7+ covers b8 and a7, and the king on
c6 protects b7. Another enemy piece may still be able to take the queen.

The [planner](../src/darkboard_mcts/planning.py) uses only visited moves
when the leading check has less than a 50% estimated chance of capture.
Both checks need at least a 50% check estimate. One enemy king square must
hold more than half the king probability. Keep the original move if it
already covers that king’s escapes. Otherwise, prefer the first direct
contact check in search order with at least 50% estimated legality that
passes the [escape and safety tests](#wild-16-mating-nets-in-168) for a
majority of the king probability.

Usually this choice must be among the first three candidates within
25 centipawns of the best backed score. If our king itself protects
the contact square, a hidden man cannot block that support, so a
searched check outside this shortlist can qualify. The thresholds and
this exception are local assumptions. A wrong king estimate, hidden
defender or blocked route can still cost material or a public refusal.

[Tests](../tests/test_planning.py) check both colors against independent
legal boards, preserve tactical responses and retry order, and exercise
the king-supported exception in search. Check evasions, pawn notices,
promotion and recapture priorities, the confirmed lone-king solver and
the static fallback keep their existing behavior.

## Berkeley ladder mates in 1.6.10

[Ciancarini and Gasparro, §4](https://dl.ifip.org/db/conf/iwec/icec2012/CiancariniG12.pdf)
give short tactical goals priority over formations. [Favini, §4.5.4](https://amsdottorato.unibo.it/id/eprint/2403/1/favini_gianpiero_tesi.pdf)
tests whether kings have neighboring escapes in sparse endings. The
Berkeley rule below is a local extension of these ideas to positions
where other men may still interfere.

For example, suppose White has a king on b6 and rooks on c7 and f5.
Against a king on d8 and knight on h6, Rc8+ leaves e7 open. Rf8#
keeps the c7 rook on the seventh rank and closes the eighth. A king
on g8 instead could take the checking rook.

The [planner](../src/darkboard_mcts/planning.py) looks at our last
two completed moves. Both must have given check. One must have ended
on the rank or file next to the edge with a matching check announcement
and a friendly rook or queen still on that square. A different major
piece must cross that line from the interior to reach the edge. Skip
this priority in check, after an opponent capture or when a promotion
already takes priority.

Consider only visited moves with at least a 50% estimated chance of
check. Use the [king escape test](../src/darkboard_mcts/king_endgame.py)
on the friendly board. Reject possible stalemates. Sum the probability
of checked kings on that edge with no escape, then multiply by the
move’s estimated chance of acceptance. Choose the highest result
strictly above 50%, preserving search order on ties and for retries.

A king that can take a major contributes zero to this sum. In Berkeley
that possibility alone does not veto the move. The thresholds and
this risk tradeoff are local choices. The product is a ranking heuristic.
Hidden defenders, blocked lines and errors in the king estimate can
cost a piece or a public refusal. [Tests](../tests/test_planning.py)
cover every edge, both major pieces and the history and score limits.

## Wild 16 queen recaptures in 1.6.11

[Ciancarini and Gasparro, §4](https://dl.ifip.org/db/conf/iwec/icec2012/CiancariniG12.pdf)
treat captures and announced pawn tries as short-term priorities.
[Ciancarini and Favini, §5.2](https://ics.uci.edu/~dechter/courses/ics-295/fall-2019/papers/2010-mtc-aij.pdf)
use control of the capture square to estimate retaliation in an exchange.
The [planner](../src/darkboard_mcts/planning.py) uses a local rule when
both priorities compete in Wild 16.

Consider the opening 1. d4 Nc6 2. b4 e5 3. b5 exd4. White learns that
a pawn was taken on d4 and one pawn capture is available. Qxd4 would
lose the queen to the unseen knight. A pawn try on c6 can take that
knight. White knows c6 is a possible source of an attack on d4, even
though the identity and location of the defender are uncertain.

After a positive pawn count, consider a queen recapture on the last
announced capture square with positive legality and capture estimates.
Check evasions and queen moves with at least a 50% check estimate come
first. Prefer a scored pawn capture on the same square, risking less
material to take the same man.

If we lost a pawn and the queen’s estimated immediate gain is negative,
also consider pawn tries on squares from which an opposing pawn or
knight could attack the queen’s destination. No intervening piece
can block such an attack. Use the existing estimate of capture value
and check pressure less refusal cost and the queen’s expected exposure
on acceptance. Rank direct pawn recaptures first, then possible attacks
on defenders. Within each group use the [pawn route comparison](#wild-16-pawn-capture-priorities-in-165),
preserving the search order on ties. Keep the queen move available.

The count guarantees a pawn capture somewhere. Individual routes can
still fail, cost time or take a less valuable man while another piece
is attacked. After a refusal the planner uses the updated view. A
zero search budget still uses the static ranking. [Tests](../tests/test_planning.py)
cover both colors, both defender types, the score boundaries, alternate
rules and the opening above with the local referee.

## Cincinnati pawn threats in 1.6.12

[Ciancarini and Gasparro, §4](https://dl.ifip.org/db/conf/iwec/icec2012/CiancariniG12.pdf)
give captures and announced pawn tries short-term priority.
[Ciancarini and Favini, §3.1](https://ijcai.org/proceedings/2007/0394.pdf)
describe the danger of an announced pawn try against a moved piece.
Our local Cincinnati rule asks which of our other pieces could be
attacked after a possible pawn capture.

For example, play 1. d4 f5 2. Qd2 f4 3. f3 a6 4. e4. The referee
announces a pawn capture for Black. After 4...fxe3 en passant, White
hears that a pawn was taken on e4. Black could now have a pawn on e3,
attacking the queen on d2. A move like Nc3 leaves the queen exposed.
Qd1 takes it off the diagonal. The bot sees its own moves and referee
messages throughout. Black’s play is shown here to explain the danger.

The [evidence model](../src/darkboard_mcts/evidence.py) looks for the
notice immediately before the opponent’s capture. The announced square
and, after a double push, the passed square are possible pawn locations
if they retain positive pawn probability. Exclude the promotion ranks.
The [planner](../src/darkboard_mcts/planning.py) considers a queen or
rook on an attacked diagonal before a quiet formation. Existing check
evasions, pawn tries, tactical priorities, likely checks and likely
captures come first. Leave the search lead alone if it already moves
a threatened major.

On the first attempt only, prefer the first visited escape in search
order with at least 50% estimated legality and less than 50% estimated
exposure. Avoid both pawn diagonals, possible landing squares and the
reported capture square. The thresholds and first-attempt limit are
local choices. A refusal gives fresh information and the bot returns
to its usual search. An expired search still uses the existing fallback.

A pawn capture may have been possible elsewhere. The actual capturer
can be another piece, or a different attacker may cover the escape.
The bot can miss a valuable capture or move a major onto an attacked
square. [Tests](../tests/test_planning.py) cover both colors, rook and
queen threats, notice timing, retries and the example above.

## Berkeley bishop retreats in 1.6.13

[Ciancarini and Gasparro, §4](https://dl.ifip.org/db/conf/iwec/icec2012/CiancariniG12.pdf)
use checks and captures to identify short-term priorities.
[Ciancarini and Favini, §3.1](https://ijcai.org/proceedings/2007/0394.pdf)
consider a pawn attack on a newly moved man. Berkeley gives no pawn
notice. Our local rule uses a diagonal check and the opponent’s quiet
reply to recognize a possible pawn attack on the checking bishop.

After 1. Nf3 e6 2. d3 Bb4+, White can answer with c3 or Nc3.
Black hears the same reply either way. The pawn on c3 could take the
bishop after 3...Nc6. The knight on c3 could not. Black can play
3...Bf8 along the path the bishop just crossed.

The [planner](../src/darkboard_mcts/planning.py) considers this response
after a single diagonal check by a possible bishop checker. An adjacent
square must have positive pawn probability, permit a quiet pawn advance
and lie between the bishop and a possible king square. Require more
than half the king estimate beyond such a block on the announced
diagonal, with no friendly piece in the way. This measures support
for the geometry. The chance of a pawn block itself can be much lower.

The reverse move must be available and visited, with at least 50%
estimated legality and less than 50% estimated exposure. Its route
must avoid the possible blocking square. The last move established
that this route was clear before the reply. The path and control
estimates follow [Ciancarini and Favini, §5.2](https://ics.uci.edu/~dechter/courses/ics-295/fall-2019/papers/2010-mtc-aij.pdf).
The thresholds and choice to retrace the path are local assumptions.

Keep other tactical priorities, likely checks and likely captures
ahead of this retreat. If the search already moves that bishop, keep
its choice. The rule applies only before our first refusal. Moving
back can waste development, leave another piece exposed or miss a
capture when the king has moved or another piece has blocked.
[Planner tests](../tests/test_planning.py) cover both colors and both
diagonals. [Referee tests](../tests/test_variant_beliefs.py) exercise
the two replies above.

## Wild 16 rook-supported queen checks in 1.6.14

A queen immediately in front of a back-rank king covers every adjacent
escape square. A rook defending the queen can rule out a king capture.
This can matter even when a different king square is more likely or
the search favors a different check.

[Ciancarini and Gasparro, §4](https://dl.ifip.org/db/conf/iwec/icec2012/CiancariniG12.pdf)
give checks short-term priority. [Favini, §§4.5.2 and 4.5.4](https://amsdottorato.unibo.it/id/eprint/2403/1/favini_gianpiero_tesi.pdf)
considers the king’s mobility and looks for trapped kings in sparse
endings. Extending this particular geometry to positions with more
defenders is a local Wild 16 heuristic. So are the thresholds below.

On the first attempt after a quiet reply, keep check evasions, pawn
notices, promotion priorities, likely captures and the existing sparse
mating net ahead of this rule. The [planner](../src/darkboard_mcts/planning.py)
considers visited queen moves with positive backed scores. Require at
least 1/16 of the king estimate directly behind the destination on the
opposing back rank. That is half the share of one square if the king
were uniformly distributed along that rank.

The queen and rook must approach along different lines. A hidden
slider along a shared rank or file can cut off the rook and take the
queen. For each defending rook, multiply the queen’s estimated legality
by the estimated chance the rook’s line is clear. Follow
[Ciancarini and Favini, §5.2](https://ics.uci.edu/~dechter/courses/ics-295/fall-2019/papers/2010-mtc-aij.pdf)
by multiplying empty-square probabilities. Require a product of at least
one half. Multiply by the king estimate on the chosen square.

If either slider is already on that file, it would attack the king
unless something intervened. The queen must capture that blocker to
complete the net. Multiply again by the estimated chance of a capture
given acceptance. Prefer the largest resulting weight above 1/64, the
share of a single square under a uniform whole-board estimate. Preserve
search order on ties and leave all remaining attempts available.

These products approximate correlated events. The king can be elsewhere,
a hidden man can obstruct the rook or another defender can take the
queen. A refusal costs clock time. [Planner tests](../tests/test_planning.py)
show both a mate and a king capture behind the same player view.

## Cincinnati blocked pawn pushes in 1.6.15

A single-step push that fails outside check can reveal an occupied
square. A pin can give the same answer. An opponent move can also
make old evidence unreliable. See [Favini, §§4.3.3–4.3.4](https://amsdottorato.unibo.it/id/eprint/2403/1/favini_gianpiero_tesi.pdf)
and the separate occupancy and legality estimates in
[Ciancarini and Favini, §5.2](https://ics.uci.edu/~dechter/courses/ics-295/fall-2019/papers/2010-mtc-aij.pdf).

Consider the special case of two opposing pawns facing each other
with the hidden pawn still on its starting rank. It cannot advance
while ours stays there. It can leave by taking one of our men on
either adjacent diagonal. The capture square would be announced.

After a quiet Cincinnati reply, when we have only our king and
pawns, the [planner](../src/darkboard_mcts/planning.py) can defer
a leading push onto that rank. Require more than half the pawn
estimate on the target and [two earlier turns](../src/darkboard_mcts/evidence.py)
on which that push failed outside check. Stop counting at our
pawn’s arrival, our last occupation or crossing of the target,
or an opposing capture that could have freed the file.

Try the first more likely legal alternative in the existing shortlist
of up to three visited moves within 25 centipawns of the best backed
value. Preserve the push for a retry. Check evasions, pawn notices,
captures on the previous move and promotion priorities take precedence.

The two-turn requirement, probability threshold and material restriction
are local choices. A pin may have lifted or a different blocker may
have moved. Delaying the push can miss a promotion opportunity and the
alternative can also be refused. The [planner tests](../tests/test_planning.py)
cover both colors and [a referee test](../tests/test_variant_beliefs.py)
shows how a capture can reopen the file.

## Berkeley pawn retries in 1.6.16

A rejected attempt returns the move to the same player. Approach C
can therefore rank an unlikely pawn attempt first because of the good
continuation after rejection. A refusal still costs time and Berkeley
announces it. [Ciancarini and Favini, §5.2](https://ics.uci.edu/~dechter/courses/ics-295/fall-2019/papers/2010-mtc-aij.pdf)
model clearance, pins and captures. [Favini, §§4.3.3–4.3.4](https://amsdottorato.unibo.it/id/eprint/2403/1/favini_gianpiero_tesi.pdf)
discusses how a refused push can reveal a blocker and how intervening
play changes the evidence.

The [planner](../src/darkboard_mcts/planning.py) uses that evidence
for a short-term priority in the style of
[Ciancarini and Gasparro, §4](https://dl.ifip.org/db/conf/iwec/icec2012/CiancariniG12.pdf).
The following conditions are local choices.

- Consider only the first attempt after a quiet reply with just our
  king and pawns left. Preserve check evasions, pawn notices and
  promotion priorities. Require a nonpromoting pawn move at the head
  of the search ranking and a refusal on that route within the last
  three opposing turns. The existing memory stops at a capture, our
  pawn move, castling or an interruption in the reversible history.
- Compare the expected refusal charge with the chance of acceptance
  times the generic piece reward. With default weights, the charge
  exceeds this reference when `90 × (1 − p) > 360 × p`, or `p < 0.20`.
  The same generous reference applies to a straight advance, even
  though it cannot capture. A queen can be worth more.
- If the charge is higher, try the first other visited move in search
  order with at least a one-half chance of acceptance. Keep the pawn
  move available. A new refusal gives the retry search fresh evidence
  and ends this priority for the turn.

A blocker can leave, a pin can lift and an opposing piece can appear
on the diagonal. A different attempt can miss that capture, delay an
advance or itself be refused. The [planner tests](../tests/test_planning.py)
pair two indistinguishable quiet replies with opposite outcomes for
the same pawn capture.

## Wild 16 promotion defense in 1.6.17

A single diagonal check against a king on its home rank has just
one possible adjacent source. An opposing pawn there could promote
next turn. A bishop or queen farther down that same line could also
be checking. In that case a king step onto the adjacent square must
fail because it stays on the checking line.

[Favini, §4.3.2](https://amsdottorato.unibo.it/id/eprint/2403/1/favini_gianpiero_tesi.pdf)
discusses the ambiguity of a diagonal check and the checked king’s
point of view. The [planner](../src/darkboard_mcts/planning.py) uses
the separate pawn and piece estimates from
[Ciancarini and Favini, §5.2](https://ics.uci.edu/~dechter/courses/ics-295/fall-2019/papers/2010-mtc-aij.pdf)
for a [short-term priority](https://dl.ifip.org/db/conf/iwec/icec2012/CiancariniG12.pdf).
These thresholds and the response order are local choices.

- Keep the search’s first evasion if it already targets the adjacent
  square. Also keep the usual order if the referee announces a pawn
  try for us or a capture on a different square.
- Try the king capture when the estimated pawn probability is at
  least one half. If that pawn could also take a rook or queen on
  promotion, allow the attempt when pawn and piece probability sum
  to at least one half and the pawn is at least as likely as a piece.
  A rook or queen already moving out of the fork in the leading
  evasion does not count toward that risk.
- If the king step is unavailable and that major piece is at risk,
  try the least valuable remaining defender that can reach the
  adjacent square. Keep search order for equal values and retain
  every other evasion.

The king attempt can cost a refusal and a fresh search. The other
defender may be pinned, its path may be blocked or it may be lost
after the capture. A refused king step alone cannot distinguish a
guarded pawn from a distant slider. The [planner tests](../tests/test_planning.py)
pair these cases and include a position where a queen must stop a
promotion mate.

## Checks after a retreat in 1.6.18

[Ciancarini and Favini, §5.2](https://ics.uci.edu/~dechter/courses/ics-295/fall-2019/papers/2010-mtc-aij.pdf)
estimate the chance of check from the enemy king's probability on
threatened squares and the chance of a clear path. The
[outcome model](../src/darkboard_mcts/outcome_model.py) applies a
local geometric constraint before adding that probability.

Suppose our rook moves from c4 to b4. If the enemy king is on g4,
at least one man must already shield it from the rook on c4. Our
opponent could never have ended a legal turn with that king in
check. Moving the rook to b4 leaves that shield in place, even if
the move captures something on b4. Multiplying individual vacancy
estimates can otherwise give this impossible check positive weight.

The same argument applies on files and diagonals. Skip a direct
check by a rook, bishop or queen when its old square lies strictly
between its new square and the candidate king. Keep other possible
checks, including a rook on b4 checking up the b-file, a check
uncovered by the departing man, and a pawn becoming a rook or queen.
A move towards the king can capture a blocker ahead. Its estimate
still uses the existing approximation for check and capture.

This changes check rewards and the search branches for likely
replies in all three variants. It leaves the persistent occupancy
maps alone. Better forecasts in aggregate can still lead to a missed
mate or an extra refusal on an individual turn. See the
[geometry tests](../tests/test_outcome_model.py) and
[search tests](../tests/test_mcts.py).

## Berkeley checks with two queens in 1.6.19

[Favini, §4.5.4](https://amsdottorato.unibo.it/id/eprint/2403/1/favini_gianpiero_tesi.pdf)
looks for isolated king locations with no adjacent escape in sparse
endings. [Ciancarini and Gasparro, §4](https://dl.ifip.org/db/conf/iwec/icec2012/CiancariniG12.pdf)
give short tactical goals priority over formations. The following
two-queen pattern and thresholds are local choices.

Suppose White has a king on a5 and queens on b2 and c3. Qg7 advances
the front queen along the diagonal. If accepted, it must have cleared
the whole line back to b2. The queens defend each other. With a black
king on h7 and pawn on e7, Qg7 is mate. With the king on h5, the same
move misses. A knight on e6 instead of the pawn could take the queen.

After a quiet reply, the [planner](../src/darkboard_mcts/planning.py)
considers this pattern when the opponent has a king and one other
man. Existing check evasions, pawn notices, promotion priorities and
ladder checks come first. Skip the pattern if the search leader is a
promotion or has at least a 50% chance of capture.

- Consider visited queen moves with a positive check estimate and at
  least a 50% chance of acceptance. The rear queen must start immediately
  behind the front one. For a king straight ahead, require a possible
  capture on arrival to remove the piece that shielded it.
- Count only adjacent king locations where the checking queen itself
  covers all neighboring squares. Keep the existing
  [king escape test](../src/darkboard_mcts/king_endgame.py) for possible
  stalemate or a king able to take an undefended major piece.
- Estimate attacks on the landing square after clearing the route,
  following [Ciancarini and Favini, §5.2](https://ics.uci.edu/~dechter/courses/ics-295/fall-2019/papers/2010-mtc-aij.pdf).
  Exclude the king from this count. Require more probability on trapped
  king locations than expected attacks by the other man.
- Rank the surviving moves by that probability times estimated acceptance.
  Defer to the usual planner if its leading rook or queen move has at
  least as much estimated mating potential after the same discount.

This is a ranking heuristic. Even a small estimated chance of mate may
change the first attempt. The king estimate can be wrong, the other man
can intervene and a refusal is public in Berkeley. The
[tests](../tests/test_planning.py) include different hidden kings for the
same view, possible defenders, retries and deadline expiry.

## Wild 16 queen safety in 1.6.20

[Ciancarini and Gasparro, §4](https://dl.ifip.org/db/conf/iwec/icec2012/CiancariniG12.pdf)
separate short-term tactical goals from plans for coordinating pieces.
[Ciancarini and Favini, §5.2](https://ics.uci.edu/~dechter/courses/ics-295/fall-2019/papers/2010-mtc-aij.pdf)
estimate the number of attackers on a square using piece probabilities
and intervening occupancy. This local rule uses that estimate before
the planner compares two-move formations.

Suppose White has a queen on c1 and a knight on f1. After Nh2 a
hidden bishop on f4 can take the queen if e3 and d2 are clear.
Nd2 blocks that diagonal and the queen protects the knight.
But if a rook is also on h1, moving the knight may open a new attack
on the queen along the first rank.

After a quiet reply in Wild 16, use the existing shortlist of up to
three visited moves within 25 centipawns of the best estimate, each
at least 50% likely to be accepted. Existing tactical priorities and
likely checks or captures come first. If the leader and at least one
alternative remain, look in search order for a knight moving from
the home rank to a square diagonally adjacent to a queen on that rank.

Require less than a 50% estimated chance of losing the knight on
arrival. Compare [control](../src/darkboard_mcts/outcome_model.py)
at the queen before and after the move, accounting for any departure
that opens another line. The [planner](../src/darkboard_mcts/planning.py)
promotes the first qualifying move only if that estimate falls.
No attempt is removed. The threshold and pattern are local choices.

The king and other defenders may be elsewhere. Even a successful block
can leave the knight open to capture, and the queen may still be
attacked from another direction. A short search may leave the move
outside the shortlist. [Tests](../tests/test_planning.py) cover both
colors, competing attacks, the formation choice, retries and deadlines.

## Cincinnati home-rank recaptures in 1.6.21

[Ciancarini and Gasparro, §4](https://dl.ifip.org/db/conf/iwec/icec2012/CiancariniG12.pdf)
use referee reports of captures, checks and pawn tries to set immediate
goals. Cincinnati can announce both a loss and a pawn capture available
elsewhere. If the loss was on our own back rank, even a pawn that made
the capture had to promote. A successful recapture on that square takes
a non-pawn. The announcement does not identify the attacker or prove
that we can capture it.

For example, White might have a queen on d1 and a pawn on e5 when
Black takes a rook on a1. White hears that a pawn can capture.
Trying Qxa1 first could remove a newly promoted queen. A hidden
blocker on b1 could instead cause a refusal, or a rook on a8 could
take the queen in return.

The [planner](../src/darkboard_mcts/planning.py) compares scored
recaptures with the current choice before evaluating formations.
Keep check evasions, a chosen promotion, a likely check or an existing
answer on the reported square. Skip castling. Require at least a 50%
chance of acceptance and at least a 50% conditional chance of capture.
A move can qualify outside the usual three-candidate shortlist.

Use the same short-term estimate as for announced pawn captures.
From the capture and check rewards, subtract the refusal cost and the
expected loss of the moving piece. The latter uses the acceptance
probability, piece value and estimated control capped at one, following
[Ciancarini and Favini, §5.2](https://ics.uci.edu/~dechter/courses/ics-295/fall-2019/papers/2010-mtc-aij.pdf).
Value the hidden target using the ordinary piece estimate. The best
recapture must beat both zero and the current estimate. Search order
breaks ties between recaptures. No action is removed.

The rank restriction, comparison and thresholds are local choices.
A sparse pawn estimate can miss a promotion and leave no likely
recapture. A rejection still costs time. [Tests](../tests/test_planning.py)
cover both colors, alternative promotions, hidden protection, tactical
priorities, refusals and deadlines.

## Berkeley queen contact checks in 1.6.22

[Favini, §4.5.4](https://amsdottorato.unibo.it/id/eprint/2403/1/favini_gianpiero_tesi.pdf)
looks for isolated kings in stalemate detection with at most two other
enemy men. The [planner](../src/darkboard_mcts/planning.py) uses the
same escape question for a different purpose. It looks for an immediate
checking move when the estimated king distribution has a single square,
even if the opponent has more material. This local extension follows
[Ciancarini and Gasparro, §4](https://dl.ifip.org/db/conf/iwec/icec2012/CiancariniG12.pdf)
in giving a short tactical goal priority over a formation.

For example, suppose White has a king on a1 and queens on b5 and b6.
The estimate puts the opposing king on c8. Qa6+ from b6 leaves c7
available. Qb8+ instead seals that escape. If the referee accepts Qb8,
the rear queen has a clear line to b8. It also covers d7 if c6 is
empty. With a black king on c8 and pawns on g6 and h7, Qb8 is mate.
A hidden knight on a6 could take the checking queen.

After a quiet reply, keep existing promotion, ladder and two-queen
priorities. Leave a leading promotion, likely capture or projected
rook or queen mating net in place. Otherwise apply these local rules.

- Consider a visited queen check on the square immediately beside the
  estimated king along a rank or file. This leaves at most two escape
  squares for other pieces to cover. Require a check estimate of at
  least one half. On the queen's own line a possible capture must
  account for the piece shielding the king.
- Require another friendly man besides the king to guard the queen
  directly or along squares cleared by the move. A king could be
  unable to recapture on an attacked square. The projected position
  must also leave the estimated king no legal flight.
- Estimate the number of other enemy attackers on the landing square
  after clearing the route, following
  [Ciancarini and Favini, §5.2](https://ics.uci.edu/~dechter/courses/ics-295/fall-2019/papers/2010-mtc-aij.pdf).
  Multiply the acceptance estimate by one minus that count. Choose the
  highest score above one half, breaking ties in search order. This
  score can be negative and is only a ranking heuristic.

A single estimated square can be wrong. Hidden defenders can take the
queen or interrupt control of a flight. A public refusal costs time.
The [tests](../tests/test_planning.py) cover both colors, alternate
hidden defenders, uncertain support, retries and the search deadline.

## Wild 16 capturer evidence in 1.6.23

[Ciancarini and Favini, §5.2](https://ics.uci.edu/~dechter/courses/ics-295/fall-2019/papers/2010-mtc-aij.pdf)
describe assigning probability one to a known occupant and normalizing
the other entries. [Ciancarini and Gasparro, §4](https://dl.ifip.org/db/conf/iwec/icec2012/CiancariniG12.pdf)
use referee announcements to identify short-term goals. Our local
[Wild 16 inference](../src/darkboard_mcts/evidence.py) combines two
observations before scoring an immediate reply.

- A zero pawn-try count **before** the enemy capture excludes both an
  ordinary pawn capture and en passant. Our own new count says nothing
  about the previous turn. On either back rank the occupant cannot be
  a pawn, even when a pawn took there and promoted.
- A friendly attack rules out a king capture. For a sliding defender,
  every intervening square must have been cleared by our last accepted
  move to that target. A pinned man still attacks a square for this
  purpose, though a recapture with that man may be illegal.

Suppose White has queens on b4 and b5. The front queen reaches b8
and is captured there. Its accepted move proves b5, b6 and b7 clear.
The queen on b4 guards b8, so the capturer must be a knight, bishop,
rook or queen. Even with seven opposing pawns reported captured, the
last one may have promoted earlier. The search reserves one piece
on b8 and redistributes the remaining mass. It reclassifies only the
minimum pawn mass needed and preserves the total enemy material count.

This adjustment applies at the root of each search and feeds its
simulations. It leaves saved observations intact. The normal search
and planner still choose among replies. With the enemy king on c7,
Qxb8+ can allow Kxb8 and a draw. A different check may be stronger.
The [tests](../tests/test_wild16_capturer.py) cover both colors, hidden
blockers, pinned defenders, en passant, retries and notice order.

## Cincinnati recapture choices in 1.6.24

[Ciancarini and Gasparro, §4](https://dl.ifip.org/db/conf/iwec/icec2012/CiancariniG12.pdf)
give immediate goals from referee messages priority over formation
plans. The [planner](../src/darkboard_mcts/planning.py) now compares
several ways to answer the same Cincinnati capture. The announcement
locates the loss. It reveals neither the capturer nor the hidden men
protecting it. Using the control estimate of
[Ciancarini and Favini, §5.2](https://ics.uci.edu/~dechter/courses/ics-295/fall-2019/papers/2010-mtc-aij.pdf),
we compare danger on the capture square with danger on the square
where a rook or queen could stay.

For example, White has Ra1, Qd1, Ke1 and Nf3.
After a loss on d4, both Qxd4 and Nxd4 might work. If a hidden knight
on c6 covers d4, losing a knight there costs less than losing the
queen. If that hidden knight is on b2 instead, Nxd4 leaves Qd1 under
attack. In both cases the same referee report is possible.

After check evasions and the existing tactical priorities, consider
a rook or queen recapture starting on our own back rank. A piece on
the edge has fewer possible attack directions than one in the center.
Require at least a one-half capture estimate and keep a likely check.
Otherwise compare scored knight attempts on that square and diagonal
pawn attempts when the referee confirms a pawn capture is available.
Neither needs a clear sliding path. Leave promotions alone.

- Require acceptance and conditional capture estimates of at least
  one half. Use the existing capture and check rewards less refusal
  cost and the expected loss of the moving man. Require a better
  estimate than the selected trade. Search order breaks ties.
- Project the alternative move and clear its route and the captured
  occupant before recomputing attacks. The major must have a defender
  other than the king. A king cannot capture on an attacked square.
  Estimated enemy control of the original square must be below the
  major’s estimated exposure after the intended recapture.

These limits and the comparison are local choices. A hidden blocker
or pin can prevent a recapture. The estimate can miss an attack on
the original square or a check elsewhere. All remaining attempts
retain their order. [Tests](../tests/test_planning.py) exercise both
colors, competing attacks, pawn hints, refusals and deadlines.

## Berkeley blockers in 1.6.25

[Ciancarini and Favini (2010), §5.2](https://ics.uci.edu/~dechter/courses/ics-295/fall-2019/papers/2010-mtc-aij.pdf)
estimate a sliding move's legality from vacancy along its route and
the chance of a pin. A known occupied square receives total probability
one across the three matrices. This local extension uses a real Berkeley
refusal to detect two cases in which the previous estimates could violate
those constraints.

First check that the bishop, rook or queen could make the move on
the player's board and the opponent's last move gave no check. If
leaving the source could expose the king, retain the usual uncertain
update. A friendly piece between king and mover still blocks the line.
Moving along that line also rules out a pin as the sole cause of refusal.

A blocker must lie strictly between the source and destination. The
first blocker cannot be the opposing king because it would already
have been in check.

- With one intervening square, reserve it for an enemy pawn or other
  piece. Use the existing proportions there, or the overall class
  estimates if both probabilities were zero. A pawn cannot remain
  on either back rank.
- With several intervening squares along a back rank, act only when
  the estimate for opposing pieces other than king and pawns is below
  one. Raise it to one at the expense of the pawn estimate. Give the
  intervening squares equal starting weights and fit them around the
  possible king locations. Exclude the square nearest the mover from
  the king estimate. The king could be behind a blocker farther along
  the route.

The [update](../src/darkboard_mcts/evidence.py) runs on real responses
and scoresheet replay. Simulated search branches retain the existing
uncertain estimate. It is still possible to misjudge the blocker's
type, lose a piece on a different line or allow mate. Later play
redistributes these probabilities. The matrices store no joint record
of all possible blockers. [Tests](../tests/test_berkeley_blockers.py)
cover both colors, pin lines, an actual referee refusal, missing
history and checkpoint restore.

## Lone king escapes in 1.6.26

[Ciancarini and Favini (2010), §5.2](https://ics.uci.edu/~dechter/courses/ics-295/fall-2019/papers/2010-mtc-aij.pdf)
estimate the legality of a king step from opposing control of the
destination. Refusal of an adjacent step is direct evidence of danger
on that square. The opponent can change the attack on the next move.

The local [strategy](../src/darkboard_mcts/strategy.py) usually charges
for reversing a move and for repeating a move from the same friendly
position. With just our king left, those costs can send a previously
successful step behind every recently refused alternative. The search
and static fallback now waive both costs outside check when all three
conditions hold.

- The same king step succeeded at least twice from this position in
  the reversible history. A capture resets that history.
- The referee refused every other neighboring destination to our king
  during the last three turns. A refusal from a different origin counts.
- The referee did not refuse this destination during those turns.

The two successes and the memory window are local choices. A single
prior success proved less reliable in replay, including one position
where the repeat gave the opponent a new mating reply. The existing
control estimate, check evasions, current-turn exclusions and search
limits still apply. The rule neither forces the step nor discards a
different exit.

In 76 selected player views from 19 games across the three variants,
refusals fell from 281 to 58 at 384 visits. All accepted moves matched.
Only two views had several legal exits, so these results say little
about survival when a choice is available. Ten views cost extra
attempts. Replaying one entire defense with each version's own refusal
history saved ten attempts and ended in the same mate.
[Tests](../tests/test_lone_escape.py) exercise both colors, all three
rules, recent danger, expired evidence and the fallback.

## Cincinnati queen recaptures in 1.6.27

[Ciancarini and Gasparro (2012), §4](https://dl.ifip.org/db/conf/iwec/icec2012/CiancariniG12.pdf)
give short-term goals such as captures priority over formation.
[Ciancarini and Favini (2010), §5.2](https://ics.uci.edu/~dechter/courses/ics-295/fall-2019/papers/2010-mtc-aij.pdf)
use control of the destination to model later replies in an exchange.
A pawn push can attack the last capturer, but gives it a turn to leave
or even take the queen. The following rule is local to this planner.

After a Cincinnati announcement that we lost a piece other than a
pawn, compare a quiet, straight pawn push with taking the capturer
immediately. The announcement identifies our loss and its square.
The opposing man could still be a pawn. Restricting the loss to a
non-pawn rules out an en passant capture on a different square.

- Keep check evasions, pawn notices, existing tactical priorities,
  likely checks or captures and promotions. Only consider the first
  attempt. A refusal can change the evidence about the recapture path.
- Use the same trade estimate as for home-rank recaptures. Both the
  legality and capture estimates must reach 50%. The best recapture
  must be by a queen and yield a positive estimate greater than the
  push's. This includes capture value, check pressure, the cost of
  refusal and the queen's exposure.
- Project the push first. Keep it if a friendly man other than the
  king would defend the queen. A king cannot take back on a square
  under further attack. Compare opposing control there with the
  estimated danger after the queen recaptures. Give the recapture
  priority only when its estimate is lower.

Across 429 selected Cincinnati player views, the change improved the
material estimate in 33, worsened it in one and left it level in the
rest. The offline grader charged the opponent's best material reply
and credited a possible recapture on that square. Positions exposing
any queen or rook fell from 155 to 150. Those exposing the newly moved
major rose from 52 to 55. A hidden defender can still win the queen.
Some views share an opening, and the opponent can adapt in later play.
These checks measure immediate exchanges and cannot establish match
strength. [Tests](../tests/test_queen_recapture.py) include both colors,
an interposition, a new defender, another moving piece and a hidden
knight that can take the queen.

## Assumptions and limits

- The early minimax player, full-board sampling (A) and long stochastic
  simulations (B) are historical alternatives. The live search uses C.
  Its one-step sum is exact for the modeled outcomes. The model approximates
  the game and treats check and capture class as conditionally independent.
  Simulated opponent replies distinguish captures by square and quiet play.
  Real observations also carry check directions and pawn counts.
- Control uses 3/7 for compatible sliders and 2/7 for knight moves. Unknown
  intermediate occupancy reduces slider reach. Control counts may exceed
  one. The three class maps conserve material and cap combined occupancy.
  Movement uses geometry in place of the original per-ply ICC trends.
  A late cold start uses public material and the most recent turn. Normal
  operation carries evidence forward in each game's checkpoint.
- Local choices include centipawn rewards, root positional terms, a 0.6
  continuation discount after a completed turn, up to five descents, and
  a 25-centipawn window for comparing up to three plans. Age bonuses
  saturate after twelve opposing turns. These choices bound work and
  reduce the influence of remote predictions.
- A supported lone-king ending uses viewer history to maintain possible
  king squares. It checks mating moves, stalemate and exposed men. With
  at most three friendly men it extends the worst message one more step.
  This is an online heuristic with no tablebase or forced-win guarantee.
- A fixed seed and fixed iteration count reproduce a search when the time
  limit does not bind. The default is 384 iterations or one second. The
  planner can promote an urgent response or a closely scored formation
  after the visit ranking. A zero budget uses the static ranking only.
