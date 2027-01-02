"""Player-visible inference for the three Darkboard occupancy matrices."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
import math
import re
from typing import Any

import chess

from darkboard_mcts.belief import BeliefState
from darkboard_mcts.priors import normalize_occupancy, opponent_priors


_CHECK_TEXT = {
    "check on rank": "CHECK_RANK",
    "check on file": "CHECK_FILE",
    "check on long diagonal": "CHECK_LONG_DIAGONAL",
    "check on short diagonal": "CHECK_SHORT_DIAGONAL",
    "check by knight": "CHECK_KNIGHT",
}
_CAPTURE = re.compile(r"\b(?:captured|capture done|capture) at ([a-h][1-8])\b", re.IGNORECASE)
_PAWN_TRIES = re.compile(r"\b(\d+) pawn (?:try|tries)\b", re.IGNORECASE)


@dataclass(frozen=True)
class RefereeEvent:
    ours: bool | None = None
    move_done: bool = False
    uci: str | None = None
    checks: tuple[str, ...] = ()
    capture_square: chess.Square | None = None
    captured_kind: str | None = None
    pawn_tries: int | None = None
    is_status: bool = False
    has_pawn_capture: bool | None = None

    @property
    def minimum_pawn_tries(self) -> int | None:
        """Cincinnati announces existence. Only Wild 16 supplies an exact count."""
        if self.pawn_tries is not None:
            return self.pawn_tries
        return int(self.has_pawn_capture) if self.has_pawn_capture is not None else None


def _event(item: Mapping[str, Any], belief: BeliefState, side: str | None = None) -> RefereeEvent:
    color = belief.color
    # The API uses structured scoresheet entries and a flattened prose log.
    # Archived benchmark logs instead carry the referee's raw result codes.
    text = str(item.get("message") or item.get("announcement") or "").lower()
    if not text and isinstance(item.get("messages"), list):
        text = " ".join(str(m).lower() for m in item["messages"])
    actor = item.get("actor")
    side = item.get("color") or side
    if actor in ("self", "opponent"):
        ours = actor == "self"
    elif side in ("white", "black"):
        ours = side == ("white" if color else "black")
    elif text.startswith(("opponent move", "move attempt")):
        ours = text.startswith("move attempt")
    elif isinstance(item.get("ply"), int):
        ours = bool(item["ply"] % 2) == color
    else:
        ours = None

    count = None
    has_capture = None
    match = _PAWN_TRIES.search(text)
    if belief.ruleset == "wild16":
        raw_count = item.get("next_turn_pawn_tries")
        if type(raw_count) is int and raw_count >= 0:
            count = raw_count
        if match:
            count = int(match[1])
        elif text == "no pawn captures":
            count = 0
    elif belief.ruleset == "cincinnati":
        raw_hint = item.get("next_turn_has_pawn_capture")
        if isinstance(raw_hint, bool):
            has_capture = raw_hint
        if text in ("has pawn capture", "has pawn captures", "no pawn captures"):
            has_capture = text.startswith("has")
    if item.get("kind") == "status" or match or text in ("no pawn captures", "has pawn capture", "has pawn captures"):
        return RefereeEvent(ours=ours, pawn_tries=count, has_pawn_capture=has_capture, is_status=True)

    square = item.get("capture_square")
    if not square and (match := _CAPTURE.search(text)):
        square = match[1]
    square = (
        chess.parse_square(square.lower()) if isinstance(square, str) and square.lower() in chess.SQUARE_NAMES else None
    )
    kind = item.get("captured_piece_announcement")
    if square is not None and not kind:
        kind = "PAWN" if "pawn captured" in text else "PIECE" if "piece captured" in text else None
    checks = tuple(c for c in (item.get("checks") or ()) if c in _CHECK_TEXT.values())
    special = item.get("special_announcement")
    if not checks:
        checks = tuple(code for phrase, code in _CHECK_TEXT.items() for _ in range(text.count(phrase)))
    if not checks and special in _CHECK_TEXT.values():
        checks = (special,)
    if not checks and (special == "CHECK_DOUBLE" or "double check" in text):
        checks = ("CHECK_DOUBLE",)

    illegal = (
        item.get("kind") == "illegal_move"
        or "illegal move" in text
        or text in ("illegal_move", "nonsense", "impossible_to_ask")
    )
    uci = item.get("move_uci") or item.get("uci")
    uci = uci if ours and isinstance(uci, str) else None
    if illegal or not item.get("move_done", True):
        return RefereeEvent(ours=ours, uci=uci)
    return RefereeEvent(
        ours=ours,
        move_done=True,
        uci=uci,
        checks=checks,
        capture_square=square,
        captured_kind=None if belief.ruleset == "berkeley" else kind,
        pawn_tries=count,
        has_pawn_capture=has_capture,
    )


def _history(belief: BeliefState, *, reverse: bool = False) -> Iterator[tuple[Mapping[str, Any], str | None]]:
    order = reversed if reverse else iter
    structured = False
    for turn in order(belief.referee_turns):
        for side in order(("white", "black")):
            for entry in order(turn.get(side) or ()):
                if isinstance(entry, Mapping):
                    structured = True
                    yield entry, side
    if not structured:
        for entry in order(belief.referee_log):
            yield entry, None


def referee_events(belief: BeliefState, start: int = 0) -> tuple[RefereeEvent, ...]:
    """One row per visible event. Never combine two projections of the same log."""
    return tuple(_event(row, belief, side) for i, (row, side) in enumerate(_history(belief)) if i >= start)


def last_opponent_move(belief: BeliefState) -> RefereeEvent | None:
    """Find this turn's opponent move and pawn hint, across our own private retries."""
    status = None
    for row, side in _history(belief, reverse=True):
        event = _event(row, belief, side)
        if event.is_status:
            if event.ours is not False and event.minimum_pawn_tries is not None and status is None:
                status = event
        elif event.move_done:
            if event.ours:
                return None
            if status is not None:
                return replace(event, pawn_tries=status.pawn_tries, has_pawn_capture=status.has_pawn_capture)
            return event
    return None


def check_direction(attacker: chess.Square, king: chess.Square) -> str | None:
    """Diagonal names are relative to the quadrant of the checked king."""
    df = chess.square_file(attacker) - chess.square_file(king)
    dr = chess.square_rank(attacker) - chess.square_rank(king)
    if not df and not dr:
        return None
    if not df:
        return "CHECK_FILE"
    if not dr:
        return "CHECK_RANK"
    if abs(df) == abs(dr):
        same_half = (chess.square_file(king) < 4) == (chess.square_rank(king) < 4)
        return "CHECK_LONG_DIAGONAL" if (df == dr) == same_half else "CHECK_SHORT_DIAGONAL"
    return "CHECK_KNIGHT" if abs(df * dr) == 2 else None


def _rows(belief: BeliefState) -> tuple[tuple[float, ...], ...]:
    return belief.opponent_king, belief.opponent_pawns, belief.opponent_pieces


def _fit(
    belief: BeliefState,
    board: chess.Board | None,
    rows: Sequence[Sequence[float]],
    totals: Sequence[float],
    *,
    empty: int = 0,
    occupied: chess.Square | None = None,
) -> BeliefState:
    fitted = normalize_occupancy(
        board, belief.color, rows, totals, empty=empty, occupied=occupied, unknown_material=belief.ruleset == "berkeley"
    )
    return replace(belief, opponent_king=fitted.king, opponent_pawns=fitted.pawns, opponent_pieces=fitted.pieces)


# Precompute geometry once. The movement model runs in the search loop too.
_PATHS = tuple(
    tuple(tuple(chess.scan_forward(chess.between(src, dst))) for dst in chess.SQUARES) for src in chess.SQUARES
)


def _destinations(color: chess.Color, group: int, source: int, occupied: int) -> int:
    if group == 0:
        return chess.BB_KING_ATTACKS[source]
    if group == 1:
        step = 8 if color else -8
        first = source + step
        if not 0 <= first < 64:
            return 0
        destinations = chess.BB_SQUARES[first]
        if chess.square_rank(source) == (1 if color else 6) and not occupied & destinations:
            destinations |= chess.BB_SQUARES[first + step]
        return destinations & ~chess.BB_BACKRANKS
    return (
        chess.BB_KNIGHT_ATTACKS[source]
        | chess.BB_DIAG_ATTACKS[source][occupied & chess.BB_DIAG_MASKS[source]]
        | chess.BB_RANK_ATTACKS[source][occupied & chess.BB_RANK_MASKS[source]]
        | chess.BB_FILE_ATTACKS[source][occupied & chess.BB_FILE_MASKS[source]]
    )


def advance_opponent(
    belief: BeliefState,
    board: chess.Board,
    *,
    capture_square: chess.Square | None = None,
    ep_square: chess.Square | None = None,
) -> BeliefState:
    """Move one expected enemy man using only the post-move player projection.

    Ciancarini & Favini §5.2. Equal move chances per mobile man, directional
    random walks for the king and pawns, ray sweeps and knight jumps for Pc.
    A capture conditions the transition on arrival at the announced square,
    or possibly just behind it after a double push (en passant).
    """
    rows = _rows(belief)
    totals = tuple(map(sum, rows))
    vacancy = [max(0.0, 1.0 - k - w - c) for k, w, c in zip(*rows)]
    occupied = board.occupied
    for sq, free in enumerate(vacancy):
        if free < 1e-10:
            occupied |= chess.BB_SQUARES[sq]
    available = chess.BB_ALL & ~occupied
    if capture_square is not None:
        available = chess.BB_SQUARES[capture_square] & ~board.occupied
        vacancy[capture_square] = 1.0
    pawn_landings = available & ~chess.BB_BACKRANKS
    if ep_square is not None:
        pawn_landings |= chess.BB_SQUARES[ep_square] & ~board.occupied
    enemy = not belief.color
    attacked = 0
    for sq in chess.scan_forward(board.occupied_co[belief.color]):
        attacked |= board.attacks_mask(sq)
    opening = (
        totals == (1.0, 8.0, 7.0)
        and rows[0][chess.E1 if enemy else chess.E8] == 1.0
        and all(rows[1][sq] == 1.0 for sq in chess.scan_forward(chess.BB_RANK_2 if enemy else chess.BB_RANK_7))
        and sum(rows[2][:8] if enemy else rows[2][-8:]) == 7.0
    )
    changes = [[0.0] * 64 for _ in rows]
    movable = 0.0
    for group, row in enumerate(rows):
        delta = changes[group]
        for source, density in enumerate(row):
            if density <= 0.0:
                continue
            if group == 1 and capture_square is not None:
                destinations = chess.BB_PAWN_ATTACKS[enemy][source] & pawn_landings
            else:
                destinations = _destinations(enemy, group, source, occupied) & available
            if group == 0:
                destinations &= ~attacked
            elif opening and group == 2 and chess.square_file(source) not in (1, 6):
                continue
            if not destinations:
                continue
            candidates = []
            paths = _PATHS[source]
            knights = chess.BB_KNIGHT_ATTACKS[source]
            norm = 0.0
            for dest in chess.scan_forward(destinations):
                weight = vacancy[dest]
                if group == 2:
                    weight *= (2 if knights & chess.BB_SQUARES[dest] else 3) / 7
                for path in paths[dest]:
                    weight *= vacancy[path]
                if weight:
                    candidates.append((dest, weight))
                    norm += weight
            if not norm:
                continue
            mass = density * norm if capture_square is not None else density
            movable += mass
            delta[source] -= mass
            for dest, weight in candidates:
                delta[dest] += mass * weight / norm

    after = [list(row) for row in rows]
    if movable:
        for row, delta in zip(after, changes):
            for sq in chess.SQUARES:
                row[sq] = max(0.0, row[sq] + delta[sq] / movable)
    elif capture_square is not None:
        # An observation can contradict the entire support of a sparse prior.
        # The announced victim type tells us nothing about the capturer.
        for row, total in zip(after, totals):
            row[capture_square] = total
    # The opponent cannot end the turn with its king still in check. A
    # distant slider ray may be intercepted by a hidden interposing piece.
    for sq in chess.scan_forward(attacked):
        if after[0][sq]:
            for source in chess.scan_forward(board.attackers_mask(belief.color, sq)):
                ray = _PATHS[source][sq]
                after[0][sq] *= 1.0 - math.prod(vacancy[p] for p in ray)
    return _fit(belief, board, after, totals, occupied=capture_square if ep_square is None else None)


def _snapshot_is_compatible(belief: BeliefState, snapshot: Mapping[str, Any]) -> bool:
    ruleset = snapshot.get("ruleset")
    if isinstance(ruleset, str) and ruleset and ruleset != belief.ruleset:
        return False

    color = snapshot.get("color")
    if isinstance(color, str) and color in {"white", "black"}:
        expected = "white" if belief.color == chess.WHITE else "black"
        if color != expected:
            return False

    game_id = snapshot.get("game_id")
    if isinstance(game_id, str) and game_id and belief.game_id and game_id != belief.game_id:
        return False

    return True


def _bounded_log_size(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return 0


def _matrix_from_snapshot(value: Any, *, fallback: tuple[float, ...]) -> tuple[float, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return fallback
    if len(value) != 64:
        return fallback
    try:
        values = tuple(float(item) for item in value)
        if not all(math.isfinite(v) and v >= 0.0 for v in values) or not math.isfinite(sum(values)):
            return fallback
        return values
    except (TypeError, ValueError, OverflowError):
        return fallback


def _board(fen: str) -> chess.Board | None:
    try:
        return chess.Board(fen)
    except ValueError:
        return None


def _initialize_if_missing(belief: BeliefState) -> BeliefState:
    """Support legacy callers that supply a public material summary without maps."""
    if not belief.material_summary or any(map(sum, _rows(belief))):
        return belief
    fresh = opponent_priors(
        visible_fen=belief.visible_fen,
        color=belief.color,
        material_summary=belief.material_summary,
        ruleset=belief.ruleset,
    )
    return replace(belief, opponent_king=fresh.king, opponent_pawns=fresh.pawns, opponent_pieces=fresh.pieces)


def restore_belief_snapshot(belief: BeliefState, snapshot: Mapping[str, Any] | None) -> BeliefState:
    """Carry compatible persisted matrices into the current API projection."""
    board = _board(belief.visible_fen)
    if isinstance(snapshot, Mapping) and _snapshot_is_compatible(belief, snapshot):
        belief = _initialize_if_missing(belief)
        rows = tuple(
            _matrix_from_snapshot(snapshot.get(name), fallback=row)
            for name, row in zip(("opponent_king", "opponent_pawns", "opponent_pieces"), _rows(belief))
        )
        totals = tuple(map(sum, _rows(belief)))
        if belief.ruleset == "berkeley":
            # A fresh API view supplies only the total. Retain the posterior
            # class proportions learned from earlier capture squares.
            non_kings = totals[1] + totals[2]
            old_pawns, old_pieces = sum(rows[1]), sum(rows[2])
            if 0 < old_pawns + old_pieces <= 15 + 1e-8 and old_pawns <= 8 + 1e-8:
                pawns = min(8.0, non_kings * old_pawns / (old_pawns + old_pieces))
                totals = totals[0], pawns, max(0.0, non_kings - pawns)
        belief = _fit(belief, board, rows, totals)
        belief = replace(belief, observed_referee_log_size=_bounded_log_size(snapshot.get("observed_referee_log_size")))
    return apply_referee_log_evidence(belief)


def _possible_en_passant(belief: BeliefState, event: RefereeEvent) -> chess.Square | None:
    """The public victim may just have jumped two squares past a hidden pawn."""
    square = event.capture_square
    rank = 3 if belief.color else 4
    if square is None or chess.square_rank(square) != rank:
        return None
    if event.captured_kind != "PAWN" and belief.ruleset != "berkeley":
        return None
    step = 8 if belief.color else -8
    double_push = chess.Move(square - 2 * step, square).uci()
    for row, side in _history(belief, reverse=True):
        previous = _event(row, belief, side)
        if previous.ours and previous.move_done:
            if previous.uci == double_push:
                return square - step
            break
    return None


def repeated_pawn_block(belief: BeliefState, move: chess.Move) -> bool:
    """Has this push failed on two earlier turns without a check or a clear route since?"""
    target = move.to_square
    route = move.uci()
    exits = chess.BB_PAWN_ATTACKS[not belief.color][target]
    failures = 0
    refused = False
    past_turn = False
    for row, side in _history(belief, reverse=True):
        event = _event(row, belief, side)
        if event.is_status:
            continue
        if event.ours is None:
            return False
        if event.ours:
            if not event.move_done:
                refused |= past_turn and event.uci == route
                continue
            try:
                previous = chess.Move.from_uci(event.uci or "")
            except ValueError:
                return False
            # Stop when our pawn arrived or we last crossed or occupied the target.
            if previous.to_square in (target, move.from_square) or previous.from_square == target:
                return False
            if chess.between(previous.from_square, previous.to_square) & chess.BB_SQUARES[target]:
                return False
        elif event.move_done:
            past_turn = True
            if refused and not event.checks:
                failures += 1
                if failures == 2:
                    return True
            refused = False
            # A pawn facing ours on its starting rank can only leave by capturing.
            if event.capture_square is not None and exits & chess.BB_SQUARES[event.capture_square]:
                return False
    return False


def possible_pawn_landings(belief: BeliefState, event: RefereeEvent) -> int:
    """Cincinnati pawn hypotheses after a capture following an affirmative notice."""
    if belief.ruleset != "cincinnati" or event.capture_square is None:
        return 0
    # A status belongs to the side about to move. In raw results the same
    # notice is attached to the preceding move. Stop at that turn boundary.
    events = (_event(row, belief, side) for row, side in _history(belief, reverse=True))
    # A private refusal is newer information. Leave retries to the search.
    capture = next((e for e in events if not e.is_status), None)
    if (
        not capture
        or not capture.move_done
        or capture.ours is not False
        or capture.capture_square != event.capture_square
    ):
        return 0
    notice = next((e for e in events if e.move_done or (e.is_status and e.ours is False)), None)
    if not notice or not notice.has_pawn_capture or (notice.move_done and not notice.ours):
        return 0

    landings = 0
    for square in (event.capture_square, _possible_en_passant(belief, event)):
        if square is not None and belief.opponent_pawns[square] > 0:
            landings |= chess.BB_SQUARES[square]
    return landings & ~chess.BB_BACKRANKS


def condition_wild16_capturer(belief: BeliefState) -> BeliefState:
    """Resolve a current non-pawn capture from the player's own evidence."""
    if belief.ruleset != "wild16":
        return belief
    events = (_event(row, belief, side) for row, side in _history(belief, reverse=True))
    last = next((e for e in events if e.move_done), None)
    if not last or last.ours is not False or last.capture_square is None:
        return belief
    target = last.capture_square
    if belief.opponent_pieces[target] == 1:
        return belief
    board = _board(belief.visible_fen)
    if board is None or board.occupied_co[not belief.color] or board.piece_at(target):
        return belief
    defenders = board.attackers_mask(belief.color, target)
    if not defenders:
        return belief

    # Use the count before the capture, never our own new pawn notice.
    # A pawn that took on the last rank has already promoted.
    notice = next((e for e in events if e.move_done or (e.is_status and e.ours is False)), None)
    previous = next((e for e in events if e.move_done), None) if notice and notice.is_status else notice
    on_back_rank = chess.BB_SQUARES[target] & chess.BB_BACKRANKS
    no_pawn_try = notice and (notice.is_status or notice.ours) and notice.pawn_tries == 0
    if not on_back_rank and not no_pawn_try:
        return belief
    # An accepted advance proves every intervening square empty. Only
    # the enemy capture at the far end has happened since.
    cleared = 0
    if previous and previous.ours and previous.uci:
        try:
            move = chess.Move.from_uci(previous.uci)
        except ValueError:
            return belief
        if move.to_square == target:
            cleared = chess.between(move.from_square, target) | chess.BB_SQUARES[move.from_square]
    if not any(not chess.between(sq, target) & ~cleared for sq in chess.scan_forward(defenders)):
        return belief

    # A king cannot take on a guarded square, even if its defender is
    # pinned. Public pawn losses can miss a promotion. Reclassify only
    # the minimum needed and preserve the total number of men.
    rows = [list(row) for row in _rows(belief)]
    kings, pawns, pieces = map(sum, rows)
    nonkings = pawns + pieces
    if nonkings < 1 - 1e-8:
        return belief
    rows[0][target] = rows[1][target] = 0.0
    rows[2][target] = 1.0
    pieces = max(1.0, pieces)
    totals = kings, max(0.0, nonkings - pieces), pieces
    return _fit(belief, board, rows, totals, occupied=target)


def apply_referee_log_evidence(belief: BeliefState) -> BeliefState:
    """Consume newly visible events exactly once, including quiet opponent turns."""
    start = belief.observed_referee_log_size
    history = referee_events(belief, start)
    board = _board(belief.visible_fen)
    cursor = start + len(history)
    if not history and not belief.referee_turns:
        cursor = min(start, len(belief.referee_log))
    if board is None:
        return replace(belief, observed_referee_log_size=cursor)
    # A cold restore late in a game has the current projection and aggregate
    # material only. Applying historical captures to that board would invent
    # evidence. Begin with the latest completed opponent move instead.
    if start == 0:
        for i in range(len(history) - 1, -1, -1):
            if history[i].move_done:
                history = history[i:]
                break
    capture_square = None
    in_check = False
    for event in history:
        if event.is_status:
            if event.ours is not False:
                belief = _pawn_hint(
                    belief, board, event.minimum_pawn_tries, ours=True, occupied=capture_square, in_check=in_check
                )
        elif event.ours is False and event.move_done:
            ep_square = _possible_en_passant(belief, event)
            capture_square = event.capture_square if ep_square is None else None
            belief = advance_opponent(belief, board, capture_square=event.capture_square, ep_square=ep_square)
            in_check = bool(event.checks)
            if in_check:
                belief = _incoming_check(belief, board, event.checks, capture_square)
            belief = _pawn_hint(
                belief, board, event.minimum_pawn_tries, ours=True, occupied=capture_square, in_check=in_check
            )
        elif not event.move_done and event.ours and event.uci:
            belief = condition_attempt(belief, board, event.uci, event, observed=True)
        elif event.capture_square is not None:
            # Our capture was already deducted from the API's public counts.
            belief = _fit(
                belief,
                board,
                _rows(belief),
                tuple(map(sum, _rows(belief))),
                empty=chess.BB_SQUARES[event.capture_square],
            )
    return replace(belief, observed_referee_log_size=cursor)


def apply_move_result_evidence(belief: BeliefState, *, uci: str, result: Mapping[str, Any]) -> BeliefState:
    """Update from a response before a fresh viewer scoresheet is available."""
    board = _board(belief.visible_fen)
    if board is not None:
        belief = _initialize_if_missing(belief)
        event = _event(result, belief)
        belief = condition_attempt(belief, board, uci, event, observed=True)
    return replace(belief, observed_referee_log_size=max(len(belief.referee_log), belief.observed_referee_log_size) + 1)


def _blocked_slide(
    belief: BeliefState,
    board: chess.Board,
    move: chess.Move,
    path: int,
    rows: list[list[float]],
    totals: list[float],
) -> BeliefState | None:
    """Recover a known occupied square or a missing back-rank piece in Berkeley."""
    single = path.bit_count() == 1
    back_rank = not path & ~chess.BB_BACKRANKS
    if not single and (not back_rank or totals[2] >= 1):
        return None
    king = board.king(belief.color)
    last = last_opponent_move(belief)
    if (
        not last
        or last.ours is not False
        or last.checks
        or king is None
        or board.occupied_co[not belief.color]
        or not board.is_pseudo_legal(move)
        or totals[1] + totals[2] < 1 - 1e-8
    ):
        return None
    # If moving could expose our king, a pin alone explains the refusal.
    source = move.from_square
    ray = chess.ray(king, source)
    if ray and not ray & chess.BB_SQUARES[move.to_square] and not chess.between(king, source) & board.occupied:
        return None

    # A king cannot be the first blocker. It would already be in check.
    # A blocker along a back rank also cannot be a pawn.
    if back_rank and totals[2] < 1:
        totals[1] = max(0.0, totals[1] + totals[2] - 1)
        totals[2] = 1.0

    if single:
        square = chess.lsb(path)
        rows[0][square] = 0.0
        if not (rows[1][square] or rows[2][square]):
            rows[1][square], rows[2][square] = totals[1], totals[2]
        return _fit(belief, board, rows, totals, occupied=square)

    # A back-rank refusal contradicts a piece estimate below one.
    # The intervening squares share one piece. The nearest one cannot
    # hold the king, even if it had the entire prior king estimate.
    nearest = chess.lsb(path) if source < move.to_square else chess.msb(path)
    rows[0][nearest] = 0.0
    if not any(rows[0]):
        rows[0] = [float(sq != nearest) for sq in chess.SQUARES]
    rows[2] = [float(bool(path & bit)) for bit in chess.BB_SQUARES]
    return _fit(belief, board, rows, totals)


def condition_attempt(
    belief: BeliefState, board: chess.Board, uci: str, event: RefereeEvent, *, observed: bool = False
) -> BeliefState:
    """Condition on a real or simulated attempt, leaving history and the viewer FEN unchanged."""
    try:
        move = chess.Move.from_uci(uci)
    except ValueError:
        return belief
    piece = board.piece_at(move.from_square)
    if piece is None or piece.color != belief.color:
        return belief
    totals = [round(sum(row), 10) for row in _rows(belief)]
    material = sum(totals)
    if not material:
        return belief
    rows = [list(row) for row in _rows(belief)]
    target = move.to_square
    path = chess.between(move.from_square, target)
    if not event.move_done:
        # Hypothetical refusals in the search have no new referee report.
        if (
            observed and belief.ruleset == "berkeley" and path
            and piece.piece_type in (chess.BISHOP, chess.ROOK, chess.QUEEN)
        ):
            updated = _blocked_slide(belief, board, move, path, rows, totals)
            if updated is not None:
                return updated
        if piece.piece_type == chess.PAWN:
            if chess.square_file(move.from_square) != chess.square_file(target):
                # A legal target can also fail through a pin or unresolved check.
                if belief.ruleset in ("berkeley", "cincinnati"):
                    last = last_opponent_move(belief)
                    king = board.king(belief.color)
                    if (
                        last
                        and not last.checks
                        and king is not None
                        and (
                            not chess.ray(king, move.from_square)
                            or chess.between(king, move.from_square) & board.occupied
                        )
                    ):
                        # With no pin or check, this diagonal is empty. A
                        # Cincinnati "yes" still holds for the remaining tries.
                        empty = chess.BB_SQUARES[target]
                        updated = _fit(belief, board, rows, totals, empty=empty)
                        if last.has_pawn_capture:
                            return _pawn_hint(updated, board, 1, ours=True, empty=empty)
                        return updated
                for row in rows:
                    row[target] *= 0.08
            else:
                path |= chess.BB_SQUARES[target]
        if path:
            for sq in chess.scan_forward(path):
                for row, total in zip(rows, totals):
                    row[sq] += total / (material * path.bit_count())
        return _fit(belief, board, rows, totals)

    if board.is_castling(move):
        rook = chess.square(7 if target > move.from_square else 0, chess.square_rank(target))
        path = chess.between(move.from_square, rook) | chess.BB_SQUARES[rook]
    empty = path | chess.BB_SQUARES[move.from_square] | chess.BB_SQUARES[target]
    if event.capture_square is not None:
        square = event.capture_square
        empty |= chess.BB_SQUARES[square]
        if belief.ruleset == "berkeley":
            # The victim's identity stays hidden. Condition on the reported
            # square, including en passant where it differs from the landing.
            mass = rows[1][square] + rows[2][square]
            if square != target:
                pawn_share = 1.0
            elif chess.BB_SQUARES[square] & chess.BB_BACKRANKS:
                pawn_share = 0.0
            elif mass:
                pawn_share = rows[1][square] / mass
            else:
                pawn_share = totals[1] / max(1.0, totals[1] + totals[2])
            pawn_share = min(totals[1], max(1.0 - totals[2], pawn_share))
            totals[1] -= pawn_share
            totals[2] = max(0.0, totals[2] - (1.0 - pawn_share))
        else:
            pawn = event.captured_kind == "PAWN" or (not event.captured_kind and rows[1][square] >= rows[2][square])
            group = 1 if pawn else 2
            totals[group] = max(0.0, totals[group] - 1.0)
    projected = board.copy(stack=False)
    projected.turn = belief.color
    projected.push(move)
    _outgoing_check(projected, belief.color, rows[0], event.checks, empty)
    updated = _fit(belief, projected, rows, totals, empty=empty)
    return _pawn_hint(updated, projected, event.minimum_pawn_tries, ours=False, empty=empty)


def _outgoing_check(board, color, king, checks, empty):
    candidates = []
    for sq in chess.scan_forward(chess.BB_ALL & ~(board.occupied | empty)):
        attackers = board.attackers_mask(color, sq) & ~board.kings
        if checks:
            directions = [check_direction(source, sq) for source in chess.scan_forward(attackers)]
            if checks == ("CHECK",):
                matches = bool(directions)
            elif checks == ("CHECK_DOUBLE",):
                matches = len(directions) >= 2
            else:
                matches = all(directions.count(code) >= checks.count(code) for code in checks)
            if matches:
                candidates.append(sq)
        elif attackers:
            # A slider at distance may be blocked by another hidden man.
            king[sq] *= 0.25 if all(chess.between(src, sq) for src in chess.scan_forward(attackers)) else 0.0
    if candidates:
        weights = [king[sq] for sq in candidates]
        if not any(weights):
            weights = [1.0] * len(candidates)
        king[:] = [0.0] * 64
        for sq, weight in zip(candidates, weights):
            king[sq] = weight


def _incoming_check(
    belief: BeliefState, board: chess.Board, checks: tuple[str, ...], occupied: chess.Square | None
) -> BeliefState:
    king = board.king(belief.color)
    if king is None:
        return belief
    rows = [list(row) for row in _rows(belief)]
    totals = tuple(map(sum, rows))
    if belief.ruleset == "berkeley" and any(code in ("CHECK_RANK", "CHECK_FILE", "CHECK_KNIGHT") for code in checks):
        # A line or knight check proves at least one non-pawn is still alive.
        non_kings = totals[1] + totals[2]
        if non_kings >= 1 - 1e-8 and totals[2] < 1:
            totals = totals[0], max(0.0, non_kings - 1), 1.0
    for code in checks:
        targets = [
            sq
            for sq in chess.scan_forward(chess.BB_ALL & ~board.occupied)
            if check_direction(sq, king) == code and not chess.between(sq, king) & board.occupied
        ]
        if not targets:
            continue
        for sq in targets:
            rows[2][sq] += 1.0 / len(targets)
            if chess.BB_PAWN_ATTACKS[not belief.color][sq] & chess.BB_SQUARES[king]:
                rows[1][sq] += 1.0 / len(targets)
    return _fit(belief, board, rows, totals, occupied=occupied)


def _pawn_hint(
    belief: BeliefState,
    board: chess.Board,
    count: int | None,
    *,
    ours: bool,
    occupied: chess.Square | None = None,
    empty: int = 0,
    in_check: bool = False,
) -> BeliefState:
    if count is None:
        return belief
    # A status after an opponent move counts *our* legal pawn tries. A move
    # response instead counts enemy pawn tries against the projected board.
    targets = 0
    unpinned = 0
    king = board.king(belief.color)
    for sq in chess.scan_forward(board.pawns if ours else board.occupied):
        diagonals = chess.BB_PAWN_ATTACKS[belief.color][sq]
        targets |= diagonals
        if (
            ours
            and not in_check
            and king is not None
            and (not chess.ray(king, sq) or chess.between(king, sq) & board.occupied)
        ):
            unpinned |= diagonals
    if not ours and belief.ruleset == "cincinnati" and board.ep_square is not None:
        targets |= chess.BB_PAWN_ATTACKS[belief.color][board.ep_square]
    targets &= ~(board.occupied | empty)
    if not targets:
        return belief
    rows = [list(row) for row in _rows(belief)]
    totals = tuple(map(sum, rows))
    affected = rows[1:] if ours else rows[1:2]
    if not count:
        empty |= unpinned & ~(chess.BB_SQUARES[occupied] if occupied is not None else 0)
    elif belief.ruleset == "cincinnati":
        # Condition on at least one target, counting a shared square once.
        # Independence is approximate. Preserve zeros when the prior has
        # support (e.g. an officer cannot have reached rank three on move one).
        squares = tuple(chess.scan_forward(targets))
        chance = 1 - math.prod(max(0.0, 1 - sum(row[sq] for row in affected)) for sq in squares)
        if chance > 1e-12:
            for row in affected:
                mass = sum(row)
                before = sum(row[sq] for sq in squares)
                if not 0 < before < mass:
                    continue
                after = min(mass, before / chance)
                outside = (mass - after) / (mass - before)
                for sq in chess.SQUARES:
                    row[sq] *= after / before if targets & chess.BB_SQUARES[sq] else outside
            return _fit(belief, board, rows, totals, occupied=occupied, empty=empty)
    for row in affected:
        for sq in chess.scan_forward(targets):
            if sq == occupied:
                continue
            # The count concerns legal captures. A pin, check or en passant
            # means it is not a direct count of occupied diagonal squares.
            if count:
                row[sq] += count / targets.bit_count()
            else:
                row[sq] *= 0.08
    return _fit(belief, board, rows, totals, occupied=occupied, empty=empty)
