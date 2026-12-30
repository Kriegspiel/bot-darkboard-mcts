# Wild 16 paired matches for 1.5.0

The first match identified problems in 1.4.0. We tested two candidate
builds on the same 50 fresh starting positions. For the final adjustment,
we reran all eight games that could exercise the change and verified that
the other 92 had identical move records across both complete runs.
The second row combines those eight replays with the 92 unchanged records.
[Game results](games.csv) list both colors for every start.
The [manifest](manifest.json) records the exact source and engine revisions.

| Newer player | Opponent | Wins | Losses | Referee draws | 700-ply stops | Score | 95% interval |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.4.0 | 1.3.1 | 73 | 4 | 11 | 12 | 84.5% | 79%–90% |
| 1.5.0 | 1.4.0 | 62 | 28 | 8 | 2 | 67% | 59%–75% |

A checkmate scores one point for its winner. A referee draw or a game still
in progress at the cutoff scores half a point per player for this comparison.
The intervals resample whole opening pairs 20,000 times. They describe
variation across this opening set. The second match directly compares
the revised bot to 1.4.0. Tuning on the same openings can make the final
estimate optimistic.

## What went wrong in 1.4.0

- Ten games ended with insufficient material. Six were bare kings, three
  were king against king and knight, and one was a bishop ending. In the
  stalemate, 1.4.0 had a king and two pawns against a king, two queens,
  a bishop and a pawn.
- Of the 12 unfinished games, five had a large material lead at ply 300.
  Each still had a queen at ply 700. The last 508 to 585 plies in those
  games contained no capture or pawn move. Across the other seven stops,
  1.4.0 ended with only a king six times and a king and knight once.
- Of 3,272 rejections, 1,723 were king moves and 934 were pawn diagonals
  without a capturable target. The same origin and destination had already
  failed in the previous three friendly turns in 709 cases. One game alone
  accounted for 711 rejections.
- Of 254 rooks and queens lost, 203 were taken immediately after moving.
  In 157 of those cases the move gave check. The opposing king took 82
  of those checking pieces. Some losses were exchanges or promotions.

## What changed

Version 1.5.0 discourages repeating the same action from the same visible
position, retains recent evidence about unsafe king destinations and
rejected routes, and favors leaving a checking line. It also considers
whether a rook or queen can be taken after moving, and encourages king
support in sparse endings. The [implementation notes](../../docs/paper-guide.md#local-extensions-in-150)
describe how these choices enter the search.

Wild 16 counts pawn captures by origin and destination. With one capture
announced, a shared target can be ruled out if another pawn could take it
without exposing the king. Checking positions and possible en passant
targets need special care. The rule identified 151 failed probes by
1.4.0 in the first match. Across 4,805 decisions with a pawn hint by
either player, all 4,139 excluded routes were illegal and all 73 routes
identified as certain captures were legal. Retries count as decisions.

## Replaying stalled endings

We restored **every** first-match cutoff with a lead of at least five
material points for 1.4.0 at ply 300, counting pawn, minor, rook and queen
as 1, 3, 5 and 9. Each replay retained the exact 300-ply prefix, including
private rejections, and the 1.3.1 opponent, seeds and 700-ply limit.
The revised bot received the same player view. All five ended in checkmate
for 1.5.0. These cases were selected for diagnosis and are separate from
the two 100-game comparisons.

| First-match opening pair | Color | Plies after resuming | Checkmate at ply |
| ---: | --- | ---: | ---: |
| 10 | White | 177 | 477 |
| 11 | Black | 34 | 334 |
| 15 | White | 309 | 609 |
| 27 | White | 53 | 353 |
| 34 | White | 267 | 567 |

## Rejections in the direct match

| Metric | 1.5.0 | 1.4.0 |
| --- | ---: | ---: |
| Turns after openings | 7,436 | 7,418 |
| Rejected attempts | 3,144 | 5,860 |
| Rejections per 100 turns | 42.3 | 79.0 |
| Turns with any rejection | 21.7% | 32.3% |
| Rejections on king steps | 1,494 | 3,736 |
| Pawn probes without a target | 704 | 904 |
| Recently rejected routes tried unsuccessfully again | 401 | 1,480 |
| Repeated moves | 602 | 981 |
| Repeated moves with at least a rook’s lead | 7 | 457 |
| Major pieces lost immediately after giving check | 100 / 940 checks | 152 / 1,186 checks |
| Of those, taken by the king | 30 | 40 |

Rejections per 100 turns can exceed 100 because rejected moves leave the
same player to move. Repeated moves refer to an identical move from an
identical friendly placement since the last capture or pawn move. The
opponent's hidden pieces may have moved. A rejection can reveal information
or lead to a successful capture on a later try.

The newer version made 46.5% fewer rejected attempts per turn
(95% paired bootstrap interval 32.7% to 57.9%, 10,000 resamples).
The two players faced different positions in these games. A player giving
frequent checks can also make its opponent's replies harder.

The release drew six games by insufficient material and two by stalemate.
At the two cutoffs it had a bare king against king, bishop and knight,
and king and knight against king, queen, rook and three pawns. In both
cases it was defending a material deficit.

## Repeated checks

The first pass against 1.4.0 scored 61 wins, 29 losses, eight referee
draws and two stops. In pair 32 as Black, the bot faced the same rank
checks repeatedly and incurred 618 rejections. Favoring an escape after
two successes cut that to 63. Across the full second pass, one win and
one draw became losses and one loss became a win.

The release requires three prior successes from the same friendly position
against the same check direction. A fresh capture or pawn hint disables
the preference. We checked every relevant decision in the first pass for
the two-success condition, including retries. The other 92 games never met
even that lower threshold. They produced identical attempts and referee
responses in both complete runs. The `played_at` column in the
[ledger](games.csv) identifies the eight games played again from the
start under the stricter rule (`7bd1f1607654`).

The repeat used identical openings, search seeds and budgets. Pair 32
as Black recorded 66 rejected attempts in the final run.
The release changed the result of one game relative to the first pass,
turning a loss into a win.
All passes share the same openings and count as one comparison.

## Same-position check at 384 iterations

The 384-iteration test compared first choices on the same archived player
projections with matching seeds and the default iteration count. We checked
legality after both choices were fixed. The first random turn per game
gave 10 rejections for 1.4.0 and 12 for 1.5.0. We then extended the sample
to five distinct uniformly sampled turns per game, including the first.

| Sample | Positions | 1.4.0 rejected | 1.5.0 rejected |
| --- | ---: | ---: |
| Five random turns per game | 500 | 77 | 64 |
| Previously rejected first choice at 96 iterations | 98 | 76 | 59 |

For the final adjustment we re-evaluated every sample that could trigger
the check preference and retained the unchanged choices elsewhere.
The 98 positions selected for a previous rejection are a separate diagnostic
sample, one per eligible game. They can overlap the random sample. These
tests measure legality of the first choice only. A full match also measures
changes in the positions reached and in the opponent's responses.

## Method and limits

- Two games per opening with the versions exchanging colors. The baseline
  included the initial position and seven fixed openings. Other starts
  used legal, quiet opening sequences of two, four or six plies. The second
  set shared no starting boards with the first or the preliminary screen.
  Pair numbers in the CSV start at zero.
- Both players used their release search and retry policies. The local
  Wild 16 referee provided separate projections, hid opponent rejections
  and announced checks and pawn counts. Each decision used 96 iterations
  or the applicable lone-king search. An eight-second guard prevented
  runaway searches. No search hit the guard or fell back. Games had no
  network latency or clocks. Prescribed opening moves count toward game
  length and are excluded from decision rates.
- For each game we replayed every attempt against the pinned referee,
  including each private rejection, and checked move results, messages,
  outcomes and lengths. Full positions were used for offline diagnostics
  only. The CSV uses lowercase piece symbols, newer player's material
  first, and records `cap` separately from `D`.
- The backend's newer engine (1.8.5) replayed both reported sets. The
  projected viewer events agreed after treating the directions of a
  double check as unordered.
- A preliminary 12-game screen of an earlier build scored 10 wins and two
  losses. It was excluded from both reported matches. These results apply
  to the specified builds, openings and budgets. They do not estimate
  a live rating or playing strength against unrelated opponents.
