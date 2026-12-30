"""Root decisions that depend on the player's recent referee history."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import chess

from darkboard_mcts.belief import BeliefState
from darkboard_mcts.evidence import RefereeEvent, check_direction
from darkboard_mcts.outcome_model import PIECE_VALUES, RefereeOutcomeEstimate


@dataclass
class TurnMemory:
    """Short-term evidence, reconstructed on demand (including after a restart)."""

    last: RefereeEvent | None
    failed: set[str] = field(default_factory=set)
    recent: Counter[str] = field(default_factory=Counter)
    unsafe: Counter[int] = field(default_factory=Counter)
    repeated: Counter[str] = field(default_factory=Counter)
    previous: chess.Move | None = None
    reversible: int = 0
    forced_pawns: set[str] = field(default_factory=set)


def turn_memory(
    belief: BeliefState, board: chess.Board, events: tuple[RefereeEvent, ...], last: RefereeEvent | None
) -> TurnMemory:
    """Undo only visible, reversible moves. Never infer an opponent move."""
    memory = TurnMemory(last)
    cursor = board.copy(stack=False)
    age = 0
    for event in reversed(events):
        if event.is_status:
            continue
        if event.ours is None or event.capture_square is not None:
            break
        if not event.ours:
            if event.move_done:
                age += 1
                if age > 24:
                    break
            continue
        if not event.uci:
            break
        try:
            move = chess.Move.from_uci(event.uci)
        except ValueError:
            break
        if not event.move_done:
            if not age:
                memory.failed.add(event.uci[:4])
            elif age <= 3:
                if (
                    cursor.piece_type_at(move.from_square) == chess.KING
                    and chess.square_distance(move.from_square, move.to_square) == 1
                ):
                    memory.unsafe[move.to_square] += 4 - age
                else:
                    memory.recent[event.uci[:4]] += 4 - age
            continue
        source, target = move.from_square, move.to_square
        piece = cursor.piece_at(target)
        if not piece or piece.color != belief.color or cursor.piece_at(source):
            break
        if memory.previous is None:
            memory.previous = move
        if (
            move.promotion
            or piece.piece_type == chess.PAWN
            or (piece.piece_type == chess.KING and chess.square_distance(source, target) > 1)
        ):
            break
        cursor.remove_piece_at(target)
        cursor.set_piece_at(source, piece)
        memory.reversible += 1
        if cursor.occupied == board.occupied and cursor.board_fen() == board.board_fen():
            memory.repeated[event.uci] += 1

    if last and last.pawn_tries:
        # Wild 16 announces a number of distinct legal (source, destination)
        # pairs. Four promotions belong to the same pair, even after a retry.
        routes = set()
        for uci in belief.legal_actions:
            if len(uci) < 4 or uci[0] == uci[2] or uci[:4] in memory.failed:
                continue
            try:
                move = chess.Move.from_uci(uci)
            except ValueError:
                continue
            if board.piece_type_at(move.from_square) == chess.PAWN:
                routes.add(uci[:4])
        if len(routes) == last.pawn_tries:
            memory.forced_pawns = routes
    return memory


def _major_safety(belief: BeliefState, board: chess.Board, move: chess.Move, piece: int) -> float:
    """Distinguish an exposed contact check from a protected or distant one."""
    target = move.to_square
    occupied = board.occupied & ~chess.BB_SQUARES[move.from_square]
    defended = board.attackers_mask(belief.color, target, occupied) & occupied
    contact = 0.0
    if not defended:
        contact = sum(belief.opponent_king[sq] for sq in chess.scan_forward(chess.BB_KING_ATTACKS[target]))
    # A pawn receiving a try can find even a defended queen. Discount the
    # exchange by at most a pawn when we can take that pawn back.
    pawns = sum(belief.opponent_pawns[sq] for sq in chess.scan_forward(chess.BB_PAWN_ATTACKS[belief.color][target]))
    cost = PIECE_VALUES[piece]
    return cost * 0.65 * contact + (cost - (100 if defended else 0)) * 0.38 * min(1.0, pawns)


def decision_adjustment(
    belief: BeliefState,
    board: chess.Board,
    move: chess.Move,
    piece: int,
    outcome: RefereeOutcomeEstimate,
    memory: TurnMemory,
) -> float:
    """Centipawn adjustment per decision, including costs paid on rejection."""
    uci = move.uci()
    route = uci[:4]
    last = memory.last
    checking = last.checks if last else ()
    source, target = move.from_square, move.to_square
    recapture = last is not None and target == last.capture_square and outcome.recapture_probability > 0
    if route in memory.failed:
        return -5000.0
    if piece == chess.PAWN and abs(target - source) == 16 and not checking:
        if chess.Move(source, (source + target) // 2).uci() in memory.failed:
            return -5000.0

    bonus = 0.0
    if recapture:
        # The fallback already has a recapture term. In tree search the
        # response branch separately prices an exchange on this square.
        bonus += 125 * outcome.recapture_probability * outcome.legal_probability
    elif route not in memory.forced_pawns:
        weight = memory.unsafe[target] if piece == chess.KING else memory.recent[route]
        bonus -= min(290, 46 * weight) * (0.4 if checking else 1)
        if not checking:
            # Exact visible-position repeats are much stronger evidence than
            # a simple reversal. A capture or pawn move resets this suffix.
            bonus -= min(850, 215 * memory.repeated[uci])
            previous = memory.previous
            if previous and (previous.to_square, previous.from_square) == (source, target):
                bonus -= min(95, 10 * memory.reversible)
    if piece in (chess.QUEEN, chess.ROOK):
        bonus -= outcome.legal_probability * _major_safety(belief, board, move, piece)
    if piece == chess.KING:
        direction = check_direction(target, source)
        if direction in checking and not recapture:
            # Along a checking rank/file the only escape is to capture the
            # checker. A diagonal check might also have come from a pawn.
            bonus -= 165 if direction in ("CHECK_FILE", "CHECK_RANK") else 70
        if not checking and board.occupied.bit_count() <= 5 and sum(belief.opponent_pieces) < 1.5:
            # Approach our passer or help a major piece close the king's box.
            step = 8 if belief.color else -8
            goals = [p + step for p in chess.scan_forward(board.pawns) if 0 <= p + step < 64]
            if goals:
                before = min(chess.square_distance(source, goal) for goal in goals)
                after = min(chess.square_distance(target, goal) for goal in goals)
                bonus += 45 * (before - after)
            elif board.queens or board.rooks:
                bonus += 55 * sum(
                    mass * (chess.square_distance(source, sq) - chess.square_distance(target, sq))
                    for sq, mass in enumerate(belief.opponent_king)
                )
    return bonus
