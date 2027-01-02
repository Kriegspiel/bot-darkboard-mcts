"""Root decisions that depend on the player's recent referee history."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import chess

from darkboard_mcts.belief import BeliefState
from darkboard_mcts.evidence import RefereeEvent, check_direction
from darkboard_mcts.outcome_model import FIRST_RECAPTURE, MIN_CONTROL, PIECE_VALUES, RefereeOutcomeEstimate


@dataclass
class TurnMemory:
    """Short-term evidence, reconstructed on demand (including after a restart)."""

    last: RefereeEvent | None
    failed: set[str] = field(default_factory=set)
    recent: Counter[str] = field(default_factory=Counter)
    unsafe: Counter[int] = field(default_factory=Counter)
    repeated: Counter[str] = field(default_factory=Counter)
    evasions: Counter[str] = field(default_factory=Counter)
    previous: chess.Move | None = None
    reversible: int = 0
    forced_pawns: set[str] = field(default_factory=set)
    excluded_pawns: set[str] = field(default_factory=set)


def turn_memory(
    belief: BeliefState, board: chess.Board, events: tuple[RefereeEvent, ...], last: RefereeEvent | None
) -> TurnMemory:
    """Undo only visible, reversible moves. Never infer an opponent move."""
    memory = TurnMemory(last)
    cursor = board.copy(stack=False)
    age = 0
    evasion = None
    for event in reversed(events):
        if event.is_status:
            continue
        if event.ours is None or event.capture_square is not None:
            break
        if not event.ours:
            if event.move_done:
                # In reverse order the check prompting a successful escape
                # comes after any rejected attempts on that same turn.
                if evasion and last and event.checks == last.checks:
                    memory.evasions[evasion] += 1
                evasion = None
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
        evasion = None
        cursor.remove_piece_at(target)
        cursor.set_piece_at(source, piece)
        memory.reversible += 1
        if cursor.occupied == board.occupied and cursor.board_fen() == board.board_fen():
            memory.repeated[event.uci] += 1
            if piece.piece_type == chess.KING and last and last.checks and not last.minimum_pawn_tries:
                evasion = event.uci

    if last and last.minimum_pawn_tries:
        _pawn_routes(memory, belief, board, last)
    return memory


def _pawn_routes(memory: TurnMemory, belief: BeliefState, board: chess.Board, last: RefereeEvent) -> None:
    """Count origin/destination pairs, including all promotions just once."""
    routes = set()
    king = board.king(belief.color)
    for uci in belief.legal_actions:
        route = uci[:4]
        if len(route) < 4 or route[0] == route[2] or route in memory.failed:
            continue
        try:
            move = chess.Move.from_uci(uci)
        except ValueError:
            continue
        source, target = move.from_square, move.to_square
        if board.piece_type_at(source) != chess.PAWN:
            continue
        routes.add(route)
        if (
            last.pawn_tries != 1
            or last.checks
            or king is None
            or chess.square_rank(target) == (5 if belief.color else 2)
        ):
            continue
        # If this pawn could capture, a second pawn attacking the same
        # square would also have a legal capture unless it exposed our king.
        # En passant may uncover a line through the victim, so skip that rank.
        attackers = chess.BB_PAWN_ATTACKS[not belief.color][target] & board.pawns & board.occupied_co[belief.color]
        for other in chess.scan_forward(attackers & ~chess.BB_SQUARES[source]):
            ray = chess.ray(king, other)
            if not ray or chess.between(king, other) & board.occupied or ray & chess.BB_SQUARES[target]:
                memory.excluded_pawns.add(route)
    possible = routes - memory.excluded_pawns
    # A Cincinnati "yes" forces a route only once all alternatives fail.
    # It cannot rule out either of two pawns attacking the same target.
    if len(possible) == last.minimum_pawn_tries:
        memory.forced_pawns = possible
    elif last.pawn_tries is not None and len(possible) < last.pawn_tries:
        # Incomplete or inconsistent history cannot justify a deduction.
        memory.excluded_pawns.clear()


def defended_after(board: chess.Board, color: chess.Color, move: chess.Move) -> bool:
    """Moving the queen or rook can uncover support along the same ray."""
    occupied = board.occupied & ~chess.BB_SQUARES[move.from_square]
    return bool(board.attackers_mask(color, move.to_square, occupied) & occupied)


def extra_retaliation_risk(
    belief: BeliefState,
    board: chess.Board,
    move: chess.Move,
    piece: int,
    outcome: RefereeOutcomeEstimate,
    memory: TurnMemory,
) -> float:
    """Additional reply probability conditional on an untyped queen recapture."""
    control = outcome.exposed_piece_capture_probability
    if (
        belief.ruleset != "berkeley"
        or piece != chess.QUEEN
        or not outcome.recapture_probability
        or not memory.last
        or memory.last.checks
        or not MIN_CONTROL < control < FIRST_RECAPTURE
        or round(sum(belief.opponent_pawns) + sum(belief.opponent_pieces), 10) <= 3
        or defended_after(board, belief.color, move)
    ):
        return 0.0
    # The marginal maps can miss a pawn's support. Use the first-retaliation
    # rate for the pawn share and leave the other share at the 2010 control
    # rate. Berkeley reveals only one capture, so mix before searching replies.
    pawn_share = outcome.pawn_capture_probability / outcome.recapture_probability
    return pawn_share * (FIRST_RECAPTURE - control)


def _major_safety(belief: BeliefState, board: chess.Board, move: chess.Move, piece: int) -> tuple[float, float]:
    """Separate the cost of king contact from the cost of giving a pawn try."""
    target = move.to_square
    defended = defended_after(board, belief.color, move)
    contact = 0.0
    if not defended:
        contact = sum(belief.opponent_king[sq] for sq in chess.scan_forward(chess.BB_KING_ATTACKS[target]))
    # A pawn receiving a try can find even a defended queen. Discount the
    # exchange by at most a pawn when we can take that pawn back.
    pawns = sum(belief.opponent_pawns[sq] for sq in chess.scan_forward(chess.BB_PAWN_ATTACKS[belief.color][target]))
    cost = PIECE_VALUES[piece]
    return cost * 0.65 * contact, (cost - (100 if defended else 0)) * 0.38 * min(1.0, pawns)


def decision_adjustment(
    belief: BeliefState,
    board: chess.Board,
    move: chess.Move,
    piece: int,
    outcome: RefereeOutcomeEstimate,
    memory: TurnMemory,
) -> tuple[float, float]:
    """Return the decision adjustment and the pawn exposure cost included in it."""
    uci = move.uci()
    route = uci[:4]
    last = memory.last
    checking = last.checks if last else ()
    source, target = move.from_square, move.to_square
    recapture = last is not None and target == last.capture_square and outcome.recapture_probability > 0
    if route in memory.failed or route in memory.excluded_pawns:
        return -5000.0, 0.0
    if piece == chess.PAWN and abs(target - source) == 16 and not checking:
        if chess.Move(source, (source + target) // 2).uci() in memory.failed:
            return -5000.0, 0.0

    bonus = 0.0
    pawn_cost = 0.0
    if recapture:
        # The fallback already has a recapture term. In tree search the
        # response branch separately prices an exchange on this square.
        bonus += 125 * outcome.recapture_probability * outcome.legal_probability
    elif route not in memory.forced_pawns:
        weight = memory.unsafe[target] if piece == chess.KING else memory.recent[route]
        bonus -= min(290, 46 * weight) * (0.4 if checking else 1)
        # With just our king, a repeated step may be the only way out.
        # Keep its normal control estimate when every other adjacent
        # destination was recently refused. A hidden move can change that.
        lone_escape = (
            board.occupied == board.kings
            and memory.repeated[uci] >= 2
            and not memory.unsafe[target]
            and all(
                memory.unsafe[sq]
                for sq in chess.scan_forward(chess.BB_KING_ATTACKS[source] & ~chess.BB_SQUARES[target])
            )
        )
        if not checking and not lone_escape:
            # Exact visible-position repeats are much stronger evidence than
            # a simple reversal. A capture or pawn move resets this suffix.
            bonus -= min(850, 215 * memory.repeated[uci])
            previous = memory.previous
            if previous and (previous.to_square, previous.from_square) == (source, target):
                bonus -= min(95, 10 * memory.reversible)
    if (
        piece == chess.PAWN
        and last
        and last.minimum_pawn_tries
        and memory.previous
        and memory.previous.to_square == source
        and chess.square_file(source) != chess.square_file(target)
    ):
        # This pawn only just gained access to the two new diagonals.
        bonus += 80
    if piece in (chess.QUEEN, chess.ROOK):
        if (
            belief.ruleset == "cincinnati"
            and piece == chess.QUEEN
            and recapture
            and not checking
            and sum(belief.opponent_pawns) + sum(belief.opponent_pieces) > 3
            and not (board.attackers_mask(belief.color, target) & ~chess.BB_SQUARES[source])
        ):
            # An announced recapture can lead the opponent straight to
            # the queen, especially with a Cincinnati pawn hint.
            bonus -= 440 * outcome.recapture_probability * outcome.legal_probability
        contact_cost, pawn_cost = _major_safety(belief, board, move, piece)
        bonus -= outcome.legal_probability * (contact_cost + pawn_cost)
    if piece == chess.KING:
        # The same view and check direction can recur in a forced shuttle.
        # Require three successes to avoid reacting to brief repeats.
        # A new capture or pawn hint can offer a different way out.
        if memory.evasions[uci] >= 3:
            bonus += 320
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
    return bonus, outcome.legal_probability * pawn_cost
