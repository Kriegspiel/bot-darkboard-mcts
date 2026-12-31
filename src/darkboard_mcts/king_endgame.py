"""King mobility in sparse endings (Favini, §4.5.4 and chapters 6–7).

Against a confirmed lone king the mask contains *all* compatible king
squares, independently of the middlegame estimates. With another man
remaining, a separate heuristic uses the estimated king map. The board
always contains only our men.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import time

import chess

from darkboard_mcts.belief import BeliefState
from darkboard_mcts.evidence import check_direction, referee_events
from darkboard_mcts.outcome_model import project_move


def _neighbors(mask: int) -> int:
    """Union of one-step king moves, excluding null moves and file wrap."""
    horizontal = chess.shift_left(mask) | chess.shift_right(mask)
    return horizontal | chess.shift_up(mask | horizontal) | chess.shift_down(mask | horizontal)


def _controlled(board: chess.Board) -> int:
    attacks = 0
    for square in chess.scan_forward(board.occupied):
        attacks |= board.attacks_mask(square)
    return attacks


def _immobile(kings: int, attacks: int) -> int:
    """King squares without an adjacent escape or an undefended capture."""
    return kings & ~_neighbors(chess.BB_ALL & ~attacks)


def mating_net_mass(
    belief: BeliefState, board: chess.Board, move: chess.Move, *, ladder_edge: int = 0
) -> float:
    """Estimate checked kings without an escape after a rook or queen move.

    Favini §4.5.4 tests for isolated kings even with other men left.
    Their moves and possible interference with sliding attacks are unknown.
    """
    after = project_move(board, move)
    kings = sum(chess.BB_SQUARES[sq] for sq, mass in enumerate(belief.opponent_king) if mass > 0)
    kings &= ~(board.occupied | after.occupied | chess.between(move.from_square, move.to_square))
    attacks = _controlled(after)
    trapped = _immobile(kings, attacks)
    if trapped & ~attacks:
        return 0.0
    if ladder_edge:
        # The Berkeley planner requires a majority on the checked edge.
        # A king able to take a major is mobile and contributes no weight.
        trapped &= ladder_edge
    elif kings & _neighbors((after.queens | after.rooks) & ~attacks):
        return 0.0
    return sum(belief.opponent_king[sq] for sq in chess.scan_forward(trapped))


def _check(board: chess.Board, target: int) -> tuple[str, ...]:
    """Check directions, measured from the checked king."""
    return tuple(
        sorted(
            check_direction(source, target) for source in chess.scan_forward(board.attackers_mask(board.turn, target))
        )
    )


def _blocked(board: chess.Board, move: chess.Move) -> int:
    """Kings cannot approach. A pawn can also be blocked on its forward path.

    A slider could never already be attacking a possible enemy king, hence
    ordinary piece moves cannot encounter an unseen blocker in this ending.
    """
    source, dest = move.from_square, move.to_square
    if board.kings & chess.BB_SQUARES[source]:
        return chess.BB_KING_ATTACKS[dest]
    if board.pawns & chess.BB_SQUARES[source]:
        return chess.BB_SQUARES[dest] | chess.between(source, dest)
    return 0


def _reference_board(belief: BeliefState, board: chess.Board) -> tuple[int, Counter[str]]:
    """Replay the reversible suffix since the most recent capture.

    Our last capture leaves only their king. Their last capture pins that
    king exactly. Work backwards from the visible disposition to avoid
    guessing the location or identity of any previously captured piece.
    """
    cursor = board.copy(stack=False)
    history = []
    repeated = Counter()
    current = board.board_fen()
    # Only a successful opposing move grants a fresh turn. Rejected own
    # attempts can occur before any accepted move or at the current tip.
    awaiting_ours = False
    captured_last = False
    seed = chess.BB_ALL
    for event in reversed(referee_events(belief)):
        if event.is_status:
            continue
        if event.ours is None:
            break
        if not event.ours:
            # A king alone cannot give check.
            if not event.move_done:  # A public rejection does not advance the king.
                continue
            if event.checks:
                return 0, repeated
            if awaiting_ours:
                break
            if event.capture_square is not None:
                seed = chess.BB_SQUARES[event.capture_square]
                break
            awaiting_ours = True
            continue
        if event.move_done != awaiting_ours:
            break
        if event.move_done and event.capture_square is not None:
            # The enemy was allowed to be in check immediately after this
            # capture. Apply the check announcement before their king moves.
            history.append((cursor, event, 0))
            captured_last = True
            break
        if not event.uci:
            break
        move = chess.Move.from_uci(event.uci)
        if event.move_done:
            piece = cursor.piece_at(move.to_square)
            if not piece or cursor.piece_at(move.from_square) or move.promotion:
                break
            before = cursor.copy(stack=False)
            before.remove_piece_at(move.to_square)
            before.set_piece_at(move.from_square, piece)
            if not before.is_pseudo_legal(move) or before.is_castling(move):
                break
            if before.board_fen() == current:
                repeated[event.uci] += 1
            history.append((cursor, event, _blocked(before, move)))
            cursor = before
            awaiting_ours = False
        elif cursor.is_pseudo_legal(move) and not cursor.is_castling(move):
            history.append((cursor, event, _blocked(cursor, move)))
    # At any other boundary, including incomplete history or promotion,
    # start from the largest possible set consistent with the visible board.
    excluded = _neighbors(cursor.kings) if captured_last else _controlled(cursor)
    kings = seed & ~(cursor.occupied | excluded)
    for after, event, blocked in reversed(history):
        if not event.move_done:
            kings &= blocked
            continue
        attacks = _controlled(after)
        kings &= ~(blocked | after.occupied)
        if event.checks:
            check = tuple(sorted(event.checks))
            kings = sum(
                chess.BB_SQUARES[square]
                for square in chess.scan_forward(kings & attacks)
                if _check(after, square) == check or (check == ("CHECK_DOUBLE",) and len(_check(after, square)) == 2)
            )
        else:
            kings &= ~attacks
        kings = _neighbors(kings) & ~(attacks | after.occupied)
    return kings, repeated


# Figure 6.6. Count central and edge king squares by bitboard intersections.
_CENTER = sum(chess.BB_SQUARES[s] for s in chess.SQUARES if 2 <= s % 8 <= 5 and 2 <= s // 8 <= 5)
_INNER_CORNERS = chess.BB_C3 | chess.BB_F3 | chess.BB_C6 | chess.BB_F6
_CORNERS = chess.BB_CORNERS | (
    _neighbors(chess.BB_CORNERS) & (chess.BB_RANK_1 | chess.BB_RANK_8 | chess.BB_FILE_A | chess.BB_FILE_H)
)


def _regions(source: int, diagonal: bool) -> tuple[int, ...]:
    """Four regions separated by the file and rank or the two diagonals."""
    regions = [0] * 4
    for target in chess.SQUARES:
        a = chess.square_file(target) - chess.square_file(source)
        b = chess.square_rank(target) - chess.square_rank(source)
        if diagonal:
            a, b = a + b, a - b
        regions[(a > 0) + 2 * (b > 0)] |= chess.BB_SQUARES[target]
    return tuple(regions)


_QUADRANTS = tuple(_regions(s, False) for s in chess.SQUARES)
_DIAGONALS = tuple(_regions(s, True) for s in chess.SQUARES)
_DISTANCES = tuple(tuple(chess.square_distance(k, s) for s in chess.SQUARES) for k in chess.SQUARES)


def _cost(board: chess.Board, kings: int) -> float:
    """Chapter 6 progress features. Lower is better for the attacking side."""
    king = chess.msb(board.kings)
    n = kings.bit_count()
    cost = 4 * (kings & _CENTER).bit_count() - 2 * (kings & _INNER_CORNERS).bit_count()
    cost -= (kings & _CORNERS).bit_count()
    cost += sum(map(_DISTANCES[king].__getitem__, chess.scan_forward(kings))) / n
    for source in chess.scan_forward(board.rooks | board.queens | board.bishops):
        piece = chess.BB_SQUARES[source]
        if piece & (board.rooks | board.queens):
            cost += n * sum(bool(region & kings) for region in _QUADRANTS[source])
        if piece & (board.bishops | board.queens):
            cost += n * sum(bool(region & kings) for region in _DIAGONALS[source])
        if piece & board.queens:
            cost += n
        cost += 500 * bool(_box(king, source) & kings) - int(bool(piece & chess.BB_KING_ATTACKS[king]))
    return cost


@lru_cache(maxsize=4096)
def _box(king: int, source: int) -> int:
    """Open rectangle between our king and a slider."""
    left, right = sorted((chess.square_file(king), chess.square_file(source)))
    bottom, top = sorted((chess.square_rank(king), chess.square_rank(source)))
    return sum(chess.BB_FILES[left + 1 : right]) & sum(chess.BB_RANKS[bottom + 1 : top])


@dataclass(frozen=True, slots=True)
class _Outcome:
    # Separate risk from progress so no positional bonus hides an immediate
    # draw or loss of a man. Impossible attempts sort last.
    risk: int
    cost: float
    worst: int = 0
    rejected: bool = False


def _try_move(board: chess.Board, kings: int, move: chess.Move) -> _Outcome:
    rejected = kings & _blocked(board, move)
    legal = kings & ~rejected
    if not legal:
        return _Outcome(3, 0.0)
    after = board.copy(stack=False)
    after.push(move)
    after.turn = board.turn
    attacks = _controlled(after)
    # A king may take an undefended man. An occupied square defended by
    # another man is already included in attacks, even on a blocked ray.
    immobile = _immobile(legal, attacks)
    mates = immobile & attacks
    stalemates = immobile & ~attacks
    losses = legal & _neighbors(after.occupied & ~attacks)
    if move.promotion and after.is_insufficient_material():
        return _Outcome(2, 1.0)
    if stalemates:
        return _Outcome(2, stalemates.bit_count() / legal.bit_count())
    if legal == mates:
        return _Outcome(0, -10000.0 if not rejected else -5000.0)

    # Group by distinguishable referee messages. The next mask is the
    # union of *all* legal replies compatible with the announced direction.
    groups = {(): legal & ~attacks}
    for square in chess.scan_forward(legal & attacks & ~mates):
        check = _check(after, square)
        groups[check] = groups.get(check, 0) | chess.BB_SQUARES[square]
    worst = _Outcome(0, _cost(board, rejected), rejected, True) if rejected else _Outcome(0, -1.0)
    for group in groups.values():
        if group:
            reply = _neighbors(group) & ~(after.occupied | attacks)
            if not reply:
                continue
            cost = _cost(after, reply)
            if cost > worst.cost:
                worst = _Outcome(0, cost, reply)
    if losses:
        # Every rook move can be vulnerable at maximal uncertainty. Prefer
        # moves that expose it to few kings while still making progress.
        return _Outcome(1, 1000 * losses.bit_count() / legal.bit_count() + max(worst.cost, 0))
    return worst


def _score_attempt(
    board: chess.Board,
    kings: int,
    move: chess.Move,
    repeats: int,
    candidates: tuple[chess.Move, ...],
    deadline: float | None,
) -> tuple[int, float]:
    result = _try_move(board, kings, move)
    cost = result.cost
    if result.worst or result.risk:
        cost += 100 * repeats
    if result.worst and board.occupied.bit_count() <= 3:
        # Figure 6.4 pruning: search one further attempt on the worst
        # message only, including a retry on the same turn.
        child = board.copy(stack=False)
        if not result.rejected:
            child.push(move)
            child.turn = board.turn
        best = 1000.0
        attempts = candidates if result.rejected else child.generate_pseudo_legal_moves()
        for attempt in attempts:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError
            if child.is_castling(attempt):
                continue
            step = _try_move(child, result.worst, attempt)
            if not step.risk:
                best = min(best, max(step.cost, 0.0))
        cost += best
    return result.risk, cost


def rank_king_endgame(
    belief: BeliefState,
    actions: tuple[str, ...],
    *,
    deadline: float | None = None,
) -> tuple[str, ...] | None:
    """Order API attempts against a confirmed lone king, or defer to MCTS."""
    side = belief.material_summary.get("black" if belief.color else "white")
    if not isinstance(side, dict) or not actions:
        return None
    count = side.get("pieces_remaining")
    if count != 1 or isinstance(count, bool):
        return None
    if deadline is not None and time.monotonic() >= deadline:
        return None
    try:
        board = chess.Board(belief.visible_fen)
        if (
            board.turn != belief.color
            or board.occupied_co[not belief.color]
            or board.kings.bit_count() != 1
            or board.is_insufficient_material()
            or not (board.rooks | board.queens | board.bishops)
            or not set(actions).issubset(belief.legal_actions)
        ):
            return None
        kings, repeated = _reference_board(belief, board)
        if not kings:
            return None
        candidates = {}
        for uci in actions:
            move = chess.Move.from_uci(uci)
            if (
                belief.ruleset == "berkeley"
                and board.piece_type_at(move.from_square) == chess.PAWN
                and chess.BB_PAWN_ATTACKS[belief.color][move.from_square] & chess.BB_SQUARES[move.to_square]
            ):
                # Berkeley always offers blind diagonal tries. A lone king
                # is never a legal pawn victim, so keep those attempts last.
                continue
            if not board.is_pseudo_legal(move) or board.is_castling(move):
                return None
            candidates[uci] = move
        if not candidates:
            return None
        moves = tuple(candidates.values())

        # The caller feeds each rejection into the next decision. Here the
        # rejected branch only informs the score of the current attempt.
        scores = {}
        for uci, move in candidates.items():
            if deadline is not None and time.monotonic() >= deadline:
                return None
            scores[uci] = _score_attempt(board, kings, move, repeated[uci], moves, deadline)
    except ValueError, TimeoutError:
        return None
    if deadline is not None and time.monotonic() >= deadline:
        return None
    return tuple(sorted(candidates, key=scores.__getitem__)) + tuple(uci for uci in actions if uci not in candidates)
