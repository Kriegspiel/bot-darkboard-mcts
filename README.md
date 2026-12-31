# bot-darkboard-mcts

This local Kriegspiel bot builds on the published work of Paolo Ciancarini,
Gian Piero Favini and Andrea Gasparro. It plays through the Kriegspiel API
using its own pieces, public material counts, referee announcements and
replies to its attempts. The server adjudicates every move. All move
selection runs locally without an LLM.

[Paper and implementation guide](docs/paper-guide.md) ·
[Companion review](https://kriegspiel.org/blog/darkboard-kriegspiel-engine-review/)

## Rulesets

Both search and checkpoint recovery use only the player's own position,
offered attempts and referee evidence. The worker retains the ruleset from
active-game discovery because the move-state response can omit it.

| Ruleset | Capture call | Pawn information | Opponent's refused attempts |
| --- | --- | --- | --- |
| Wild 16 (`wild16`) | Square and pawn or piece | Exact number of routes | Private |
| Cincinnati (`cincinnati`) | Square and pawn or piece | At least one or none | Public, coordinates hidden |
| Berkeley (`berkeley`) | Square only | None | Public, coordinates hidden |

A refusal leaves the turn with the same player. A positive Cincinnati call
can cover multiple captures. Berkeley + Any (`berkeley_any`) is separate
and unsupported. Set `KRIEGSPIEL_SUPPORTED_RULE_VARIANTS` to a comma-separated
subset to limit new listings and lobby activity. With the variable unset,
the worker advertises all three at startup. Previously assigned games on
any of the three rulesets can still finish.

In Cincinnati, the bot estimates the probability of at least one reachable
capture and revises the remaining targets after a refusal. Berkeley starts
with the initial pawn fraction of 8/15 among non-kings and updates its
estimate as evidence arrives. Its search combines capture branches that
produce identical announcements. The bundled historical priors and archive
benchmark tools remain specific to Wild 16.

## How the bot chooses a move

1. Rebuild three opponent occupancy maps from the last checkpoint, material
   counts and new viewer-visible evidence. Advance them on quiet replies too.
2. Score the API attempts for legality, material, safety, information and
   position. Use recent rejections, repeated positions and counted pawn
   captures to refine that ordering. It also serves as a deterministic fallback.
3. Use Approach C to grow a search tree of attempts and referee outcomes.
   Average all modeled outcomes at a fresh leaf. Take the highest expected
   value among the bot's continuations. Extend tactical exchanges.
4. Check urgent responses and compare formations for closely ranked moves.
   When public material confirms a lone opponent king, the specialized
   search can instead compare worst-case progress over possible king squares.
5. Submit the selected API attempt. After rejection, record the new evidence
   and search the remaining attempts on the same turn.

The [paired matches](benchmarks/paired-1.5.0) compare successive releases
and revisit five endgames where version 1.4.0 stalled with a material lead.
The [first 300-game baseline](benchmarks/base-1.0.0) measured version 1.0.0.
Results from local games describe the tested versions, opponents and budgets
only. See [benchmarking](docs/benchmarking.md) for reproducibility and coverage.

The runtime is intentionally conservative:

- registers listed by default
- defaults to one active game
- runs one bot process with one lightweight runner thread per active game
- chooses one enabled ruleset at random for its open game below the active-game cap
- samples compatible bot-vs-bot lobby joins at most once per minute with 10% probability
- submits only public API move attempts and never receives hidden-board data
- stores its own per-game belief matrices and referee-log cursor under `.bot-state.json.games/`
- exposes one-move model weights through `DARKBOARD_MODEL_*` environment overrides
- searches public referee outcomes with bounded MCTS and falls back to the deterministic evaluator on malformed state
- applies deterministic public-state quiescence adjustments under
  `DARKBOARD_QUIESCENCE_*` environment overrides
- applies metaposition-inspired positional adjustments under
  `DARKBOARD_METAPOSITION_*` environment overrides
- applies benchmark-driven long-game urgency under
  `DARKBOARD_ENDGAME_*` environment overrides
- can load reviewed aggregate priors from `priors.json` or
  `DARKBOARD_PRIORS_PATH`
- does not learn continuously in production and does not model individual
  opponents

For local paired matches on any of the three rulesets, install the
`bot-stockfish` arena extra in the sibling checkout and run from there.

```bash
python scripts/arena.py --ruleset berkeley --candidate darkboard --opponent simple \
  --darkboard-root ../bot-darkboard-mcts --darkboard-seconds 1 --runtime-seeds --pairs 4
```

The `simple` baseline uses the move policy from a local `bot-simple-heuristics`
checkout. The referee runs separately and only projects the player's view.
The arena measures local computation and omits service polling and live clocks.

MCTS runtime controls:

- `DARKBOARD_MCTS_ENABLED`
- `DARKBOARD_MCTS_TIME_BUDGET_SECONDS` (clamped to 0-8 seconds)
- `DARKBOARD_MCTS_MAX_ITERATIONS`
- `DARKBOARD_MCTS_EXPLORATION`
- `DARKBOARD_MCTS_SELECTION_RULE` (default `visits`, optional `value`)
- `DARKBOARD_MCTS_SEED`

The defaults allow one second and 384 iterations per search. A short game
clock reduces the time allowance, and the bot skips the usual one-second
retry delay below ten seconds. A zero search budget keeps the static
evaluator. The elapsed time includes preparing that fallback. Any individual
evaluation or expansion already underway can finish past the deadline.

Outcome model weights currently include:

- `DARKBOARD_MODEL_CAPTURE_VALUE_SCALE`
- `DARKBOARD_MODEL_CHECK_PRESSURE`
- `DARKBOARD_MODEL_RECAPTURE_BONUS`
- `DARKBOARD_MODEL_ILLEGAL_ATTEMPT_PENALTY`
- `DARKBOARD_MODEL_SAFETY_PENALTY_SCALE`
- `DARKBOARD_MODEL_CHECKING_PIECE_VULNERABILITY_SCALE`
- `DARKBOARD_MODEL_DEVELOPMENT_SCALE`
- `DARKBOARD_MODEL_LEGAL_DEVELOPMENT_FLOOR`

Quiescence weights currently include:

- `DARKBOARD_QUIESCENCE_CAPTURE_CHAIN_SCALE`
- `DARKBOARD_QUIESCENCE_RECAPTURE_CHAIN_SCALE`
- `DARKBOARD_QUIESCENCE_IMMEDIATE_LOSS_SCALE`
- `DARKBOARD_QUIESCENCE_CHECKING_PIECE_VULNERABILITY_SCALE`
- `DARKBOARD_QUIESCENCE_PROMOTION_RACE_SCALE`
- `DARKBOARD_QUIESCENCE_INFORMATIVE_PROBE_PENALTY_SCALE`
- `DARKBOARD_QUIESCENCE_MAX_ADJUSTMENT`

Metaposition weights currently include:

- `DARKBOARD_METAPOSITION_INFORMATION_SCALE`
- `DARKBOARD_METAPOSITION_MATERIAL_BALANCE_SCALE`
- `DARKBOARD_METAPOSITION_PAWN_ADVANCEMENT_SCALE`
- `DARKBOARD_METAPOSITION_PROMOTION_PRESSURE_SCALE`
- `DARKBOARD_METAPOSITION_OPEN_FILE_SCALE`
- `DARKBOARD_METAPOSITION_FRIENDLY_OPEN_FILE_SCALE`
- `DARKBOARD_METAPOSITION_CONTROLLED_SQUARES_SCALE`
- `DARKBOARD_METAPOSITION_KING_EDGE_SCALE`
- `DARKBOARD_METAPOSITION_CHECKMATING_PRESSURE_SCALE`
- `DARKBOARD_METAPOSITION_MAX_ADJUSTMENT`

Endgame urgency weights currently include:

- `DARKBOARD_ENDGAME_START_PLY`
- `DARKBOARD_ENDGAME_FULL_PLY`
- `DARKBOARD_ENDGAME_MATERIAL_ADVANTAGE_START`
- `DARKBOARD_ENDGAME_MATERIAL_ADVANTAGE_FULL`
- `DARKBOARD_ENDGAME_LOW_OPPONENT_MATERIAL_START`
- `DARKBOARD_ENDGAME_LOW_OPPONENT_MATERIAL_FULL`
- `DARKBOARD_ENDGAME_CAPTURE_SCALE`
- `DARKBOARD_ENDGAME_CHECK_SCALE`
- `DARKBOARD_ENDGAME_PROMOTION_SCALE`
- `DARKBOARD_ENDGAME_QUIET_PENALTY`
- `DARKBOARD_ENDGAME_ILLEGAL_PENALTY`
- `DARKBOARD_ENDGAME_MAX_ADJUSTMENT`

Aggregate prior controls:

- `DARKBOARD_PRIORS_PATH` optionally points at a reviewed aggregate priors file
  instead of the default repository-root `priors.json`
- `darkboard-generate-priors <archive.json|jsonl> <priors.json>` generates a
  candidate file from prepared completed Wild 16 game archives

See [`docs/priors-format.md`](docs/priors-format.md) for the reviewed file
format and data policy.

Benchmark reporting:

- `darkboard-benchmark-report <archive.json|jsonl> <report.md>` generates a
  Markdown report from prepared completed Wild 16 archive exports
- `--manifest benchmark.json` adds required matchups, target game counts,
  commits, time budgets, and provider-availability flags
- `--json-output report.json` writes the machine-readable report payload
- `darkboard-run-local-benchmark <archive.jsonl>` can generate reproducible
  local Wild 16 bot-only archive exports from `ks-game` for operator-reviewed
  baseline batches
- `--progress-every N` prints streaming progress during large local benchmark
  runs; use `0` to disable progress output

See [`docs/benchmarking.md`](docs/benchmarking.md) for the manifest schema and
coverage rules.

## Development

```bash
python3.15 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Runtime

Create a local `.env` from `.env.example`, set the owner email, then register
and run:

```bash
python bot.py --register
python bot.py --poll-seconds 2
```

Multiple instances should use separate env and state files:

```bash
python bot.py \
  --env-file instances/darkboard.env \
  --state-file instances/darkboard-state.json
```

The same entrypoint is also exposed as:

```bash
darkboard-mcts-bot --poll-seconds 2
```

The main loop uses `KRIEGSPIEL_ACTIVE_GAME_DISCOVERY_LIMIT=100` by default when
discovering assigned active games, then starts one runner thread per active game.
Existing runner threads are not stopped only because a later capped discovery
response omits them; each runner exits when its own game-state poll reports
completion or unavailability. Darkboard remains intentionally conservative with
`KRIEGSPIEL_MAX_ACTIVE_GAMES=1` by default because MCTS search is CPU-heavy. The
local JSON state file is protected by an in-process lock, but separate bot
identities should still use separate state files so belief snapshots and tokens
do not mix.

A production host can run the bot with
`deploy/kriegspiel-darkboard-mcts-bot.service` once credentials have been
created on that host. Set `KRIEGSPIEL_BOT_LISTED=false` only for private
testing accounts.

## Sources

The [paper guide](docs/paper-guide.md) links the two 2007 papers, the
2009 and 2010 search papers, the 2012 planner and both related theses to
their implementation modules, tests and known differences.

### Checkpoint recovery

The configured state file holds tokens and cooldown/migration metadata. Beliefs
are stored separately in `<state-file>.games/`, with only active runner snapshots
cached in memory. Each meaningful evidence change is checkpointed atomically,
including failed move attempts; unchanged snapshots skip the write.

Startup migrates the old `beliefs` map before runners start, preserving and
verifying a mode-0600 `<state-file>.legacy-<hash>.bak` backup. Interrupted imports
resume safely; corrupt/conflicting state fails closed. Keep all backups private.
Completed checkpoints are removed only after server confirmation. Missing
assignments, HTTP errors and shutdown preserve durable state. Old checkpoints
are checked one per discovery cycle without loading lifetime beliefs into RAM.

After gameplay on the new layout, do not restore the migration backup alone to
run an older bot: offline recovery must include the current per-game snapshots.
Use separate state paths per process; sharing one path between processes is not
supported.

`PYTHONPATH=src python scripts/benchmark_checkpoints.py` measures synthetic
100/10,000-game persistence work in temporary files without production state.

### Python runtime

Use CPython 3.15.2 (see `.python-version`). Production environments are managed by `ks-deploy python-runtime`; keep the system Python unchanged.
