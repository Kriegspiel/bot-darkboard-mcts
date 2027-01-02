# Release Notes

## 1.6.27 — Cincinnati queen recaptures

- After losing a non-pawn piece, Darkboard can recapture immediately
  with its queen when a quiet pawn push would leave it exposed. The
  recapture must offer a better exchange and lower estimated danger.
  Check evasions, pawn notices, promotions and retries keep their
  existing priorities.
- In 429 selected views, five fewer positions exposed a major piece,
  though the moving major was vulnerable in three more positions.
  At five seconds remaining on 181 selected turns, refusals fell from
  35 to 26. Neither version ran out of time. See the
  [comparison and limits](docs/paper-guide.md#cincinnati-queen-recaptures-in-1627).
- Wild 16, Berkeley, search budgets, fallback, checkpoints and
  dependencies are unchanged.

## 1.6.26 — Repeated escapes with a lone king

- When only its king remains outside check, Darkboard can retry a step
  that succeeded twice without the usual repetition and reversal costs.
  Every other adjacent square must have been refused recently, and the
  return square must have no recent refusal.
- In 76 selected turns across Wild 16, Cincinnati and Berkeley the two
  versions played the same accepted moves. Refusals fell from 281 to
  58 overall, with ten turns requiring more attempts. The opponent
  can change which exits are safe. See the
  [evidence and limits](docs/paper-guide.md#lone-king-escapes-in-1626).
- Search budgets, retry delays, checkpoints and dependencies are unchanged.

## 1.6.25 — Berkeley evidence from refused moves

- When a rook, bishop or queen cannot move past one square, Darkboard
  can now mark that square occupied. It first rules out check and a
  possible pin. A refusal along a back rank can also reveal that an
  opposing piece survives even when the model expected only pawns.
- Across 324 selected retries, exposed rooks and queens fell from
  146 to 122. Results later in the game were mixed. Across all 259
  turns in the four latest games, there were five fewer refusals and
  one fewer exposed major, but the material estimate after the strongest
  reply fell by 900 centipawns in total. See the
  [evidence and limits](docs/paper-guide.md#berkeley-blockers-in-1625).
- Cincinnati, Wild 16, search limits, fallback, checkpoint format and
  dependencies are unchanged.

## 1.6.24 — Cincinnati recapture choices

- When a rook or queen would recapture from its own back rank, the
  planner can use a knight or try an announced pawn capture on the
  same square if the expected trade improves. The major needs support
  from a man besides the king and lower estimated risk where it stays.
- An unseen attacker can still take the major. A pin or blocker can
  cost a refused attempt. See the
  [decision rule and limits](docs/paper-guide.md#cincinnati-recapture-choices-in-1624).
- Berkeley, Wild 16, search limits, fallback, saved beliefs and
  dependencies are unchanged.

## 1.6.23 — Wild 16 capturer evidence

- When our men guard the capture square and a pawn cannot remain
  there, search now accounts for an enemy piece there. This can
  reveal a promotion missed by the public pawn count.
- Search still chooses whether to recapture. A pin can make a reply
  illegal and swapping the last pieces can give up a win for a draw.
  See the [evidence and limits](docs/paper-guide.md#wild-16-capturer-evidence-in-1623).
- Berkeley, Cincinnati, saved beliefs, search limits and dependencies
  are unchanged.

## 1.6.22 — Berkeley queen contact checks

- When the king estimate points to one square, the planner can try a
  protected queen check beside it on the same rank or file. Other
  pieces can help close the escape squares.
- A mistaken king estimate or hidden defender can cost a queen. A
  refused attempt is public and costs time. See the
  [decision rule and limits](docs/paper-guide.md#berkeley-queen-contact-checks-in-1622).
- Cincinnati, Wild 16, check evasions, search limits, fallback,
  dependencies and saved beliefs are unchanged.

## 1.6.21 — Cincinnati home-rank recaptures

- After a loss on our own back rank, compare the immediate recapture
  with a pawn try elsewhere or a quieter plan. A pawn reaching that
  rank had to promote. Check evasions, selected promotions and likely
  checks still come first.
- A hidden blocker can cost another attempt and a defender may take
  the recapturing piece. See the
  [decision rule and limits](docs/paper-guide.md#cincinnati-home-rank-recaptures-in-1621).
- Berkeley, Wild 16, search limits, fallback, dependencies and saved
  beliefs are unchanged.

## 1.6.20 — Wild 16 queen safety

- When several quiet moves score closely, the planner can develop
  a back-rank knight to block an open diagonal to a queen on the
  same rank. It checks whether the move reduces the estimated number
  of attackers, including any line the departing knight opens.
- The knight may become a target and a different line may still
  threaten the queen. See the
  [decision rule and limits](docs/paper-guide.md#wild-16-queen-safety-in-1620).
- Berkeley, Cincinnati, check evasions, pawn hints, search limits,
  fallback, dependencies and saved beliefs are unchanged.

## 1.6.19 — Berkeley checks with two queens

- When the opponent has a king and one other man, consider a close
  queen check after a quiet reply. If two queens start side by side
  on the same line, advancing the front one can seal every escape
  while keeping both queens defended.
- A hidden defender can still take a queen. The king may be elsewhere
  and a refused attempt can cost time. See the
  [decision rule and limits](docs/paper-guide.md#berkeley-checks-with-two-queens-in-1619).
- Cincinnati, Wild 16, check evasions, promotion priorities, time
  budgets, fallback, dependencies and saved beliefs are unchanged.

## 1.6.18 — Checks after a retreat

- In all three variants, a rook, bishop or queen no longer earns
  check credit for looking back through the square it just left.
  A blocker that shielded the enemy king on that line is still there.
- Checks on a new line, discoveries by another piece, promotions and
  captures of blockers ahead remain possible. See the
  [model and limits](docs/paper-guide.md#checks-after-a-retreat-in-1618).
- Check forecasts improved across earlier games. Individual search
  decisions can still worsen, including missed mates. Time limits,
  fallback, dependencies and saved beliefs are unchanged.

## 1.6.17 — Wild 16 promotion defense

- When a diagonal check reaches our king on its home rank, look for
  a pawn one move from promotion. Try a king capture if the evidence
  is strong enough. If promotion could also take a rook or queen,
  another defender may answer when the king cannot.
- A hidden bishop or queen can give the same check. The king attempt
  can cost a retry and another defender may be lost. See the
  [decision rule and limits](docs/paper-guide.md#wild-16-promotion-defense-in-1617).
- No changes to Berkeley, Cincinnati, double checks, pawn notices,
  time budgets, fallback, dependencies or saved beliefs.

## 1.6.16 — Berkeley pawn retries

- With just our king and pawns left, the first move after a quiet
  reply can now defer a recently refused pawn attempt. The planner
  compares its chance of acceptance with the existing refusal cost
  and looks for a more likely legal move.
- Keep the pawn move available on a retry. An opponent may have
  moved a blocker or offered a capture since the earlier refusal.
  The alternative can cost another attempt or delay an advance.
  See the [decision rule and limits](docs/paper-guide.md#berkeley-pawn-retries-in-1616).
- No changes to Cincinnati, Wild 16, check evasions, promotion
  priorities, time budgets, fallback, dependencies or saved beliefs.

## 1.6.15 — Cincinnati blocked pawn pushes

- When only our king and pawns remain, a push onto the opposing
  pawn rank can wait after two refusals on earlier turns. Look
  for a likely blocking pawn and a closely scored alternative
  with a better chance of acceptance. Keep the push available.
- A diagonal capture can free the blocker. The original refusals
  could also have come from a pin. An alternative can cost another
  retry or delay promotion. See the [decision rule and limits](docs/paper-guide.md#cincinnati-blocked-pawn-pushes-in-1615).
- No changes to Berkeley, Wild 16, check evasions, pawn notices,
  time budgets, fallback, dependencies or saved beliefs.

## 1.6.14 — Wild 16 rook-supported queen checks

- Before the first attempt after a quiet reply, look for a queen
  check that could trap a back-rank king. Require a rook defending
  from a different line and consider whether the queen must capture
  a blocker on the king’s file.
  See the [decision rule and limits](docs/paper-guide.md#wild-16-rook-supported-queen-checks-in-1614).
- The king may be elsewhere. A hidden blocker or another defender
  can cost the queen, and a refused attempt can cost clock time.
  Existing check evasions, pawn announcements, promotion priorities,
  likely captures and the sparse mating rule still come first.
- No changes to Berkeley or Cincinnati play, time budgets, fallback,
  dependencies or saved beliefs.

## 1.6.13 — Berkeley bishop retreats

- After a diagonal check and a quiet answer, consider whether a
  blocking pawn might attack the bishop. Before making another
  quiet move, the bot can now return the bishop along its last path.
- The king may have moved or a different piece may have blocked.
  Retreating can waste a turn or leave another piece exposed.
  See the [decision rule and limits](docs/paper-guide.md#berkeley-bishop-retreats-in-1613).
- Keep tactical priorities, ordinary retries and the static fallback.
  No changes to Cincinnati, Wild 16, clocks, dependencies or checkpoints.

## 1.6.12 — Cincinnati pawn threats

- When an opponent receives a pawn capture notice and then captures,
  check whether the pawn could attack a queen or rook. After a double
  push, consider an en passant capture on the passed square as well.
- Before a quiet plan, try a promising escape once. Another piece
  might have made the capture or be guarding the escape. A refusal
  costs a fresh search and the usual wait if at least ten seconds
  remain. See the [decision rule and limits](docs/paper-guide.md#cincinnati-pawn-threats-in-1612).
- Preserve tactical priorities, ordinary retries and the static
  fallback. No changes to Wild 16, Berkeley, clock limits, dependencies
  or checkpoints.

## 1.6.11 — Wild 16 queen recaptures

- When the referee announces a pawn try, prefer taking the same man
  with a pawn before committing the queen. After losing a pawn, a
  risky queen recapture can also wait while a pawn tries to remove
  a possible knight or pawn defender.
- A try can miss or take a less valuable piece. Each refusal costs
  another search and, with at least ten seconds left, the usual
  one-second wait. See the [decision rule and limits](docs/paper-guide.md#wild-16-queen-recaptures-in-1611).
- Preserve check evasions, likely queen checks, retry order and the
  static fallback. No changes to Cincinnati, Berkeley, clock limits,
  dependencies or checkpoints.

## 1.6.10 — Berkeley ladder mates

- After two consecutive checks, keep a rook or queen on a line next
  to the edge while another tries to close the king’s escapes. Require
  a majority of the king estimate on the trapped edge after accounting
  for the chance of a refusal.
- The attempt can still cost a public refusal or a major piece. Another
  defender may intervene, or the king may be elsewhere. See the
  [decision rule and limits](docs/paper-guide.md#berkeley-ladder-mates-in-1610).
- Keep check evasions, promotions, capture responses, retry order and
  the static fallback. No changes to Cincinnati, Wild 16, clock limits,
  dependencies or checkpoints.

## 1.6.9 — Cincinnati contact checks

- When choosing between checks by the same rook or queen, prefer a
  supported check next to the likely enemy king if it covers every
  modeled escape. Stay within the usual shortlist unless our own king
  protects the checking square directly.
- An unseen defender can still capture the checker. A mistaken king
  estimate can also cost material or a public refusal. See the
  [decision rule and limits](docs/paper-guide.md#cincinnati-contact-checks-in-169).
- Preserve check evasions, urgent pawn and capture responses, retries,
  clock limits and the static fallback. No changes to Wild 16,
  Berkeley, dependencies, settings or checkpoints.

## 1.6.8 — Wild 16 mating nets

- When the opponent has two men left and seven pawn captures have
  been announced, look for a queen or rook check that also covers
  the king’s escape squares. Skip this priority if the same move
  could trap a king without check or let it take a major piece.
- A hidden promotion can leave the pawn estimate one step from the
  back rank. Require most of the pawn estimate farther back. Another
  man may still intervene or cause a retry. See the
  [model and limits](docs/paper-guide.md#wild-16-mating-nets-in-168).
- Check evasions, pawn tries, the confirmed lone-king search and
  the static fallback retain their priorities. No changes to
  Cincinnati, Berkeley, clock limits, dependencies or checkpoints.

## 1.6.7 — Berkeley queen and rook safety

- If the referee recently refused a king step, prefer moving the same
  queen or rook to a different square when the search finds a close
  alternative. Keep friendly support when the original target has it.
- A refusal records a past threat. The opponent may have moved since
  then. Keep the original move available and preserve check evasions,
  likely checks and captures, and the existing tactical priorities.
  See the [decision rule and limits](docs/paper-guide.md#berkeley-major-piece-safety-in-167).
- Wild 16, Cincinnati, the static fallback, clock limits, dependencies,
  settings and checkpoints are unchanged.

## 1.6.6 — Cincinnati pawn captures after a refusal

- Keep looking for a confirmed pawn capture when each individual try
  looks unlikely. Rank the routes by expected gain, including refusal
  cost, and reconsider the remaining attempts after a miss.
- Cincinnati announces refusals to the opponent. The extra tries can
  reveal information and cost time. The normal one-second retry wait
  applies while at least ten seconds remain. See the
  [planner and tradeoffs](docs/paper-guide.md#cincinnati-retries-in-166).
- Check evasions, straight promotion safeguards, the clock cap and the
  static fallback are unchanged. No changes to Wild 16, Berkeley,
  dependencies, settings or saved games.

## 1.6.5 — Wild 16 pawn capture priorities

- When the referee announces a pawn try, consider captures outside the
  usual shortlist before committing to a quiet move. Skip refused routes
  and routes ruled out by the exact count.
- Use the cost of a private refusal to order attempts even when every
  route looks unlikely. This can mean more retries. Each retry adds a
  one-second wait while at least ten seconds remain on the clock. Below
  that threshold, the bot skips the wait and keeps its existing search
  cap and fallback. See the [model and limits](docs/paper-guide.md#wild-16-pawn-capture-priorities-in-165).
- Keep existing check responses, search values and static fallback.
  No changes to Cincinnati, Berkeley, dependencies, settings or checkpoints.

## 1.6.4 — Berkeley promotion captures

- Before a planned straight queen promotion, try one diagonal with the
  same pawn. Prefer the target with fewer expected attackers. A successful
  probe captures a non-pawn while promoting.
- Restrict this priority to the first attempt of a turn and skip recent
  failed routes. A miss costs time and gives a public refusal. See the
  [model and limits](docs/paper-guide.md#berkeley-promotion-captures-in-164).
- Check responses, the static fallback, Cincinnati and Wild 16 keep their
  previous behavior. No configuration, dependency or checkpoint changes.

## 1.6.3 — Cincinnati pawn-capture priorities

- When the referee confirms a pawn capture is possible, consider profitable
  tries even outside the planner's usual shortlist. A capture can now
  improve on a straight promotion while still promoting.
- Weigh the expected gain against refusal cost and the risk of losing the
  moved piece. Preserve check evasions and skip already rejected routes.
  See the [model and assumptions](docs/paper-guide.md#cincinnati-pawn-capture-priorities-in-163).
- No changes to the Wild 16 or Berkeley rules, settings, dependencies or
  saved games.

## 1.6.2 — Wild 16 pawn replies

- Consider whether a quiet move gives the opponent a pawn try against the
  moved piece. Weigh its loss and possible recovery in the search using
  the player's pawn map and the value of the exposed piece.
- Keep a single reply for captures on the same square. The search never
  learns which hidden man took the piece. See the
  [model and assumptions](docs/paper-guide.md#wild-16-pawn-tries-in-162).
- Cincinnati, Berkeley, the static fallback and deployment settings keep
  their previous behavior. No dependency or checkpoint changes.

## 1.6.1 — Berkeley queen exchanges

- Account for a possible immediate reply to an unsupported queen recapture.
  Use the estimated pawn share of the announced target in both the search
  and the static fallback. Berkeley still produces one untyped capture.
- Preserve check evasions, sparse endings and the Cincinnati and Wild 16
  exchange models. Checkpoints, settings and dependencies are unchanged.

## 1.6.0 — Cincinnati and Berkeley

- Register and synchronize the three supported rulesets, select compatible
  lobbies and keep the discovered ruleset through retries and restarts.
- Model Cincinnati's yes/no pawn signal across possible targets. Keep the
  signal after a refusal without assuming only one capture exists.
- Carry fractional material estimates in Berkeley, merge indistinguishable
  capture branches in MCTS and preserve lone-king play when blind pawn
  attempts are offered. Public rejections never advance the position.
- Discount unsupported queen recaptures in Cincinnati. Preserve owner-written
  descriptions while migrating the original Wild 16 profile template.
- Use the local geometric priors for the two new rulesets. Wild 16 retains
  its existing priors. No new runtime dependencies are required.

## 1.5.1 — Public spectator preference

Darkboard chooses Public for its own seat in every active game, including
games resumed after a restart. The opponent can still restrict access.
Failed requests retry independently of move selection.

## 1.5.0 — Rejections and endgame conversion

- Remember recently rejected routes and unsafe king destinations. Prefer
  leaving an announced checking line while preserving possible recaptures.
- Use the Wild 16 pawn count to resolve captures and group promotion
  choices by their origin and destination.
- Discourage repeated moves from the same visible position. In sparse
  endings, bring the king toward friendly pawns or the opposing king.
- Account for exposed queen and rook moves, including contact checks.
  See the [paired match results](benchmarks/paired-1.5.0).
- Existing checkpoints, API behavior and service settings remain compatible.

## 1.4.0 — Referee search and priority planning

- Grow an Approach C search tree across turns. Weight the full modeled
  outcome set at each new leaf and maximize over available continuations.
  Root selection defaults to visits. Set `DARKBOARD_MCTS_SELECTION_RULE=value`
  for value ordering with the new search.
- Condition the three occupancy maps on movement, check geometry, pawn
  counts, captures and private retries. Include observation age and exchange
  sequences in evaluation.
- Add priority planning and an online search for supported lone-king endings.
- Reconsider remaining attempts on rejection and limit thinking and retry
  delays under clock pressure.
- Update local benchmark projections, seeds and retry handling. Runner
  version 2 records these changes. Existing checkpoints remain readable.

## 1.3.1 — Spectator consent

The bot opts in to the human opponent’s spectator setting and individual approvals for each game. Spectating starts off.

## 1.3.0 — Python 3.15

- Declare the released Kriegspiel engine in development dependencies so benchmark tests also work in a clean checkout.

- Move the supported runtime to CPython 3.15.2 and validate the complete test suite on that interpreter.

## 1.2.3 — 2026-10-25

Split belief persistence into atomic per-game checkpoints, migrate and verify legacy state with a protected backup, and clean up server-confirmed completed games. Active runner memory and checkpoint work no longer grow with lifetime game history.

These notes summarize the packaged bot runtime release history reconstructed
from the current repository state. Add a new section at the top when the
package version changes or when runtime, deployment-facing, or user-visible bot
behavior changes. Test-only and docs-only changes do not need entries unless
they affect operator workflow.

## bot-darkboard-mcts v. 1.2.2

- **Bot Identity**: `darkboardmcts`, the listed Darkboard-inspired Wild 16 bot.
- **Rulesets**: supports `wild16` only and never reads hidden-board backend
  internals.
- **Runtime Shape**: runs one process with one lightweight runner thread per
  active game, defaults to one active game, restores per-game belief snapshots,
  and keeps local belief state in `.bot-state.json`.
- **Lobby Policy**: can keep one Wild 16 human-joinable lobby game open and can
  join compatible bot-created Wild 16 waiting games with 10% probability on a
  one-minute scan.
- **Policy**: samples public-state opponent priors, updates belief from referee
  evidence, ranks moves with bounded public-outcome MCTS, uses deterministic
  fallback evaluation, tactical quiescence, metaposition-inspired positional
  scoring, reviewed aggregate priors, and benchmark-driven endgame urgency.
- **Research Tooling**: includes repeatable benchmark reporting and local
  Wild 16 bot-only benchmark runs for reviewed baseline batches.
