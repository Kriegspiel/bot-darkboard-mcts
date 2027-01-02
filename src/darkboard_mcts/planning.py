"""Priority level planning after root search (Ciancarini & Gasparro, 2012)."""

from __future__ import annotations

import time

import chess

from darkboard_mcts.belief import BeliefState
from darkboard_mcts.evaluation import ActionScore
from darkboard_mcts.evidence import (
    RefereeEvent,
    check_direction,
    last_opponent_move,
    possible_pawn_landings,
    referee_events,
    repeated_pawn_block,
)
from darkboard_mcts.king_endgame import mating_net_mass
from darkboard_mcts.outcome_model import PIECE_VALUES, cleared_path, control_at, path_clear_probability, project_move
from darkboard_mcts.strategy import defended_after, turn_memory


# Gasparro appendices B–C use three candidates. The cutoff is unpublished.
_MAX_CANDIDATES = 3
_MARGIN_CP = 25


def apply_priority_plan(
    belief: BeliefState,
    actions: tuple[str, ...],
    scores: dict[str, ActionScore],
    *,
    deadline: float | None = None,
) -> tuple[str, ...]:
    """Prefer a critical reaction or the strongest two-step plan among near ties.

    Scores are backed root estimates in centipawns. Keep the search ordering
    for ties and retries, and discard an unfinished plan when time runs out.
    """
    if len(actions) < 2 or (deadline is not None and time.monotonic() >= deadline):
        return actions
    try:
        board = chess.Board(belief.visible_fen)
        moves = {uci: chess.Move.from_uci(uci) for uci in actions}
    except ValueError:
        return actions
    color = belief.color
    board.turn = color
    king = board.king(color)
    if (
        king is None
        or board.occupied_co[not color]
        or any(not move or move.drop or board.color_at(move.from_square) != color for move in moves.values())
    ):
        return actions

    event = last_opponent_move(belief)
    if event and event.checks:
        # The announcement identifies a line, not the checker's square. Retain
        # both directions and all fallback attempts if a probe is rejected.
        result = tuple(sorted(actions, key=lambda uci: not _can_evade(board, king, moves[uci], event.checks)))
        if belief.ruleset == "wild16" and not event.minimum_pawn_tries:
            result = _promotion_defense(belief, board, king, event, result, moves)
        return actions if deadline is not None and time.monotonic() >= deadline else result

    if actions[0] not in scores:
        return actions
    best = max(scores[uci].score for uci in actions if uci in scores)
    candidates = [
        uci
        for uci in actions
        if uci in scores and scores[uci].legal_probability > 0 and scores[uci].score >= best - _MARGIN_CP
    ]
    if candidates and candidates[0] != actions[0]:
        candidates = []
    priority = None
    for uci in candidates:
        move = moves[uci]
        pawn = board.piece_type_at(move.from_square) == chess.PAWN
        diagonal = chess.square_file(move.from_square) != chess.square_file(move.to_square)
        recapture = (
            event
            and move.to_square == event.capture_square
            and (scores[uci].capture_probability > 0 or not belief.observed_referee_log_size)
            and (not pawn or diagonal)
        )
        pawn_try = event and event.minimum_pawn_tries and pawn and diagonal
        if move.promotion or recapture or pawn_try:
            priority = uci
            break

    if event and event.minimum_pawn_tries:
        # A short-term goal can lie outside the formation shortlist (ICEC 2012, §4).
        priority = _pawn_priority(belief, board, event, moves, scores, priority or actions[0]) or priority
    elif belief.ruleset == "cincinnati" and not priority and candidates:
        priority = _contact_check(belief, board, moves, scores, candidates[:_MAX_CANDIDATES])
        if (
            not priority
            and len(candidates) > 1
            and event
            and event.capture_square is None
            and _likely_blocked_push(belief, board, moves[actions[0]])
        ):
            for uci in candidates[1:_MAX_CANDIDATES]:
                if scores[uci].legal_probability > scores[actions[0]].legal_probability:
                    priority = uci
                    break
    elif belief.ruleset == "berkeley":
        priority = _promotion_probe(belief, board, moves, scores, priority or actions[0]) or priority
        if not priority and not (event and event.capture_square is not None):
            priority = _ladder_check(belief, board, moves, scores)
            if not priority and event:
                priority = _queen_battery(belief, board, moves, scores) or _supported_contact(
                    belief, board, moves, scores
                )
        if not priority and event and event.capture_square is None and board.occupied == board.kings | board.pawns:
            priority = _pawn_retry_alternative(belief, board, event, moves, scores)
    elif belief.ruleset == "wild16" and not priority and not (event and event.capture_square is not None):
        priority = _mating_net(belief, board, moves, scores)
        if not priority and event:
            priority = _rook_contact(belief, board, moves, scores)
    if belief.ruleset == "cincinnati" and event and event.capture_square is not None:
        if chess.square_rank(event.capture_square) == (0 if color else 7):
            # Even if a pawn took our piece, it had to promote here. A
            # separate pawn try can be less urgent than this recapture.
            priority = _best_recapture(board, event.capture_square, moves, scores, priority or actions[0]) or priority
        priority = _lighter_recapture(belief, board, event, moves, scores, priority or actions[0]) or priority
    if priority:
        if deadline is not None and time.monotonic() >= deadline:
            return actions
        return _first(actions, priority)
    if not candidates:
        return actions

    top = scores[actions[0]]
    if max(top.check_probability, top.capture_probability) >= 0.5 or (belief.ply <= 1 and event is None):
        return actions
    if belief.ruleset == "cincinnati" and event and event.capture_square is not None and not event.minimum_pawn_tries:
        escape = _major_escape(belief, board, event, moves, scores)
        if not escape and event.captured_kind == "PIECE" and board.queens:
            escape = _queen_recapture(belief, board, event.capture_square, moves, scores)
        if escape:
            return actions if deadline is not None and time.monotonic() >= deadline else _first(actions, escape)

    if belief.ruleset == "berkeley" and board.bishops and event and event.capture_square is None:
        retreat = _bishop_retreat(belief, board, moves, scores)
        if retreat:
            return actions if deadline is not None and time.monotonic() >= deadline else _first(actions, retreat)

    shortlist = [uci for uci in candidates if scores[uci].legal_probability >= 0.5][:_MAX_CANDIDATES]
    if len(shortlist) < 2 or shortlist[0] != actions[0]:
        return actions

    if belief.ruleset == "wild16" and event and event.capture_square is None and not event.minimum_pawn_tries:
        shield = _queen_shield(belief, board, moves, scores, shortlist)
        if shield:
            return actions if deadline is not None and time.monotonic() >= deadline else _first(actions, shield)

    lead = moves[actions[0]]
    if belief.ruleset == "berkeley" and board.piece_type_at(lead.from_square) in (chess.QUEEN, chess.ROOK):
        # A refused king step is evidence of control (AI 2010, §5.2).
        # Prefer a near tie for the same piece without giving up support.
        unsafe = turn_memory(belief, board, referee_events(belief), event).unsafe
        if lead.to_square in unsafe:
            supported = defended_after(board, color, lead)
            for uci in shortlist[1:]:
                move = moves[uci]
                if move.from_square != lead.from_square or move.to_square in unsafe:
                    continue
                if not supported or defended_after(board, color, move):
                    return actions if deadline is not None and time.monotonic() >= deadline else _first(actions, uci)

    if not (board.pawns or any(belief.opponent_pawns)):
        return actions
    blockers = sum(
        chess.BB_SQUARES[sq]
        for sq in chess.SQUARES
        if belief.opponent_king[sq] + belief.opponent_pawns[sq] + belief.opponent_pieces[sq] >= 0.5
    )
    ratings = {}
    for uci in shortlist:
        move = moves[uci]
        # The second move tests a possible formation. Only the first action
        # can be sent to the referee, and the opponent's reply is unknown.
        projected = project_move(board, move)
        cleared = chess.between(move.from_square, move.to_square) | chess.BB_SQUARES[move.to_square]
        if board.is_queenside_castling(move):
            cleared |= chess.BB_SQUARES[chess.square(1, chess.square_rank(move.from_square))]
        remaining = blockers & ~cleared
        rating = _goals(projected, remaining)
        for follow in projected.generate_pseudo_legal_moves():
            if deadline is not None and time.monotonic() >= deadline:
                return actions
            if follow.from_square == move.to_square and follow.to_square == move.from_square:
                continue
            path = chess.between(follow.from_square, follow.to_square) | chess.BB_SQUARES[follow.to_square]
            if path & remaining:
                continue
            projected.push(follow)
            rating += _goals(projected, remaining)
            projected.pop()
        ratings[uci] = rating

    if deadline is not None and time.monotonic() >= deadline:
        return actions
    return _first(actions, max(shortlist, key=ratings.__getitem__))


def _queen_shield(
    belief: BeliefState,
    board: chess.Board,
    moves: dict[str, chess.Move],
    scores: dict[str, ActionScore],
    shortlist: list[str],
) -> str | None:
    """Develop a knight to screen a back-rank queen from a hidden slider."""
    home = chess.BB_RANK_1 if belief.color else chess.BB_RANK_8
    knights, queens = board.knights & home, board.queens & home
    if not knights or not queens:
        return None
    for uci in shortlist:
        move = moves[uci]
        if not knights & chess.BB_SQUARES[move.from_square] or scores[uci].exposed_piece_capture_probability >= 0.5:
            continue
        # Landing one diagonal step ahead of the queen seals the whole ray.
        for queen in chess.scan_forward(queens & chess.BB_PAWN_ATTACKS[not belief.color][move.to_square]):
            after = project_move(board, move)
            risk = control_at(cleared_path(belief, board, move), after, queen)
            if risk < control_at(belief, board, queen):
                return uci
    return None


def _bishop_retreat(
    belief: BeliefState,
    board: chess.Board,
    moves: dict[str, chess.Move],
    scores: dict[str, ActionScore],
) -> str | None:
    """A pawn blocking a diagonal check can attack the bishop on the next turn."""
    events = referee_events(belief)
    if not events or not events[-1].move_done or events[-1].ours is not False:
        return None  # Berkeley announces refusals. Only intervene on the first attempt.
    check = next((e for e in reversed(events[:-1]) if e.move_done), None)
    if not check or not check.ours or not check.uci or check.checks not in (
        ("CHECK_LONG_DIAGONAL",), ("CHECK_SHORT_DIAGONAL",),
    ):
        return None
    try:
        previous = chess.Move.from_uci(check.uci)
    except ValueError:
        return None
    bishop = previous.to_square
    if board.piece_type_at(bishop) != chess.BISHOP or next(iter(moves.values())).from_square == bishop:
        return None
    # Retrace the path known to be clear before the opponent's reply.
    retreat = chess.Move(bishop, previous.from_square).uci()
    score = scores.get(retreat)
    if (
        retreat not in moves or not score
        or score.legal_probability < 0.5
        or score.exposed_piece_capture_probability >= 0.5
    ):
        return None

    # The king may have moved instead. Require a majority of its estimate
    # beyond a possible pawn block on the announced diagonal.
    blockers = 0
    for square in chess.scan_forward(chess.BB_PAWN_ATTACKS[belief.color][bishop] & ~board.occupied):
        # A quiet pawn move needs the square one step behind the blocker
        # open, even for a double push. A pawn cannot start on a back rank.
        origin = square + (8 if belief.color else -8)
        if 8 <= origin < 56 and not board.piece_at(origin) and belief.opponent_pawns[square] > 0:
            blockers |= chess.BB_SQUARES[square]
    path = chess.between(bishop, previous.from_square) | chess.BB_SQUARES[previous.from_square]
    if not blockers or path & blockers:
        return None
    support = sum(
        mass
        for king, mass in enumerate(belief.opponent_king)
        if mass
        and chess.between(bishop, king) & blockers
        and not chess.between(bishop, king) & board.occupied
        and check_direction(bishop, king) == check.checks[0]
    )
    return retreat if support > 0.5 else None


def _major_escape(
    belief: BeliefState,
    board: chess.Board,
    event: RefereeEvent,
    moves: dict[str, chess.Move],
    scores: dict[str, ActionScore],
) -> str | None:
    """React to a possible pawn attack before spending a quiet turn on formation."""
    lead = next(iter(moves.values()))
    if lead.to_square == event.capture_square or lead.promotion:
        return None
    landings = possible_pawn_landings(belief, event)
    attacks = 0
    for square in chess.scan_forward(landings):
        attacks |= chess.BB_PAWN_ATTACKS[not belief.color][square]
    threatened = attacks & (board.queens | board.rooks)
    if not threatened or threatened & chess.BB_SQUARES[lead.from_square]:
        return None

    # Keep search order. An affirmative notice does not identify the capturer,
    # so avoid a speculative recapture at either of the possible pawn squares.
    for uci, move in moves.items():
        if not threatened & chess.BB_SQUARES[move.from_square]:
            continue
        if move.to_square == event.capture_square or (attacks | landings) & chess.BB_SQUARES[move.to_square]:
            continue
        score = scores.get(uci)
        if score and score.legal_probability >= 0.5 and score.exposed_piece_capture_probability < 0.5:
            return uci
    return None


_LADDER_LINES = (
    (chess.BB_RANK_1, chess.BB_RANK_2, "CHECK_RANK"),
    (chess.BB_RANK_8, chess.BB_RANK_7, "CHECK_RANK"),
    (chess.BB_FILE_A, chess.BB_FILE_B, "CHECK_FILE"),
    (chess.BB_FILE_H, chess.BB_FILE_G, "CHECK_FILE"),
)


def _ladder_check(
    belief: BeliefState,
    board: chess.Board,
    moves: dict[str, chess.Move],
    scores: dict[str, ActionScore],
) -> str | None:
    """Keep one major on a recent checking line and close the adjacent edge."""
    majors = board.queens | board.rooks
    if majors.bit_count() < 2:
        return None
    recent = [event for event in referee_events(belief) if event.ours and event.move_done][-2:]
    if len(recent) < 2 or any(not event.checks or not event.uci for event in recent):
        return None
    try:
        checks = [(chess.BB_SQUARES[chess.Move.from_uci(e.uci).to_square], e.checks) for e in recent]
    except ValueError:
        return None

    best = 0.5
    choice = None
    for edge, line, direction in _LADDER_LINES:
        if not any(square & majors & line and direction in directions for square, directions in checks):
            continue
        # Keep the checking line intact. A different major crosses it
        # from the interior to reach the edge.
        sources = majors & ~(edge | line)
        for uci, move in moves.items():
            if not sources & chess.BB_SQUARES[move.from_square] or not edge & chess.BB_SQUARES[move.to_square]:
                continue
            score = scores.get(uci)
            if score is None or score.check_probability < 0.5 or score.legal_probability <= best:
                continue
            mass = mating_net_mass(belief, board, move, ladder_edge=edge)
            value = mass * score.legal_probability
            if value > best:
                best, choice = value, uci
    return choice


def _queen_battery(
    belief: BeliefState,
    board: chess.Board,
    moves: dict[str, chess.Move],
    scores: dict[str, ActionScore],
) -> str | None:
    """Extend two aligned queens to cover every flight of a possible edge king."""
    if board.queens.bit_count() < 2:
        return None
    side = belief.material_summary.get("black" if belief.color else "white")
    if not isinstance(side, dict) or side.get("pieces_remaining") != 2:
        return None
    first = next(iter(moves))
    lead = moves[first]
    if lead.promotion or scores[first].capture_probability >= 0.5:
        return None

    best = 0.0
    choice = None
    for uci, move in moves.items():
        score = scores.get(uci)
        if not score or score.legal_probability < 0.5 or score.check_probability <= 0:
            continue
        source, target = move.from_square, move.to_square
        if board.piece_type_at(source) != chess.QUEEN:
            continue
        # The front queen travels directly away from its neighbor. Acceptance
        # proves the whole line between them clear, so neither can be taken by a king.
        partners = board.queens & chess.BB_KING_ATTACKS[source]
        if not any(chess.between(rear, target) & chess.BB_SQUARES[source] for rear in chess.scan_forward(partners)):
            continue
        adjacent = chess.BB_KING_ATTACKS[target]
        covered = adjacent | chess.BB_SQUARES[target]
        possible = adjacent & ~(board.occupied | chess.between(source, target))
        # A king straight ahead was already shielded from the front queen.
        # A contact check on that line has to capture the shield.
        if not score.capture_probability:
            possible &= ~chess.ray(source, target)
        mass = sum(
            belief.opponent_king[sq] for sq in chess.scan_forward(possible)
            if not chess.BB_KING_ATTACKS[sq] & ~covered
        )
        value = mass * score.legal_probability
        if value <= best or not mating_net_mass(belief, board, move):
            continue
        # The other man could still take the checking queen.
        conditioned = cleared_path(belief, board, move)
        risk = control_at(conditioned, project_move(board, move), target) - sum(
            conditioned.opponent_king[sq] for sq in chess.scan_forward(adjacent)
        )
        if mass > risk:
            best, choice = value, uci

    if choice and choice != first and board.piece_type_at(lead.from_square) in (chess.ROOK, chess.QUEEN):
        if mating_net_mass(belief, board, lead) * scores[first].legal_probability >= best:
            return None
    return choice


def _supported_contact(
    belief: BeliefState,
    board: chess.Board,
    moves: dict[str, chess.Move],
    scores: dict[str, ActionScore],
) -> str | None:
    """Try a protected contact net when the king estimate has a single square."""
    if not board.queens:
        return None
    kings = [sq for sq, mass in enumerate(belief.opponent_king) if mass > 0]
    if len(kings) != 1:
        return None
    king = kings[0]
    first = next(iter(moves))
    lead = moves[first]
    if lead.promotion or scores[first].capture_probability >= 0.5:
        return None
    if board.piece_type_at(lead.from_square) in (chess.ROOK, chess.QUEEN) and mating_net_mass(belief, board, lead):
        return None

    best = 0.5
    choice = None
    for uci, move in moves.items():
        source, target = move.from_square, move.to_square
        # Rank or file contact leaves at most two flights for other pieces to cover.
        if board.piece_type_at(source) != chess.QUEEN or chess.square_manhattan_distance(target, king) != 1:
            continue
        score = scores.get(uci)
        if not score or score.legal_probability <= best or score.check_probability < 0.5:
            continue
        if not score.capture_probability and chess.ray(source, target) & chess.BB_SQUARES[king]:
            continue
        # A successful move clears its own path. A defender using only those
        # squares cannot be screened when the king tries to take the checker.
        after = project_move(board, move)
        cleared = chess.between(source, target) | chess.BB_SQUARES[source]
        # Our king cannot recapture on a square under further attack.
        defenders = after.attackers_mask(belief.color, target) & ~after.kings
        if not any(not chess.between(sq, target) & ~cleared for sq in chess.scan_forward(defenders)):
            continue
        if not mating_net_mass(belief, board, move):
            continue
        # Count only non-king attackers. They can still take the queen.
        conditioned = cleared_path(belief, board, move)
        risk = control_at(conditioned, after, target) - conditioned.opponent_king[king]
        value = score.legal_probability * (1.0 - risk)
        if value > best:
            best, choice = value, uci
    return choice


def _pawn_retry_alternative(
    belief: BeliefState,
    board: chess.Board,
    event: RefereeEvent,
    moves: dict[str, chess.Move],
    scores: dict[str, ActionScore],
) -> str | None:
    """In Berkeley pawn endings, a refused route can still score well through its retry branch."""
    lead = next(iter(moves))
    move = moves[lead]
    top = scores[lead]
    if move.promotion or board.piece_type_at(move.from_square) != chess.PAWN:
        return None
    # Even crediting a generic piece on acceptance, the expected refusal
    # charge exceeds that immediate reward. Keep new routes available.
    if top.legal_probability * top.piece_reward >= top.legality_penalty:
        return None
    memory = turn_memory(belief, board, referee_events(belief), event)
    # A refusal on this turn gives fresh evidence. Let the retry search use it.
    if memory.failed or not memory.recent[lead]:
        return None
    for uci in moves:
        if uci != lead and uci in scores and scores[uci].legal_probability >= 0.5:
            return uci
    return None


def _likely_blocked_push(belief: BeliefState, board: chess.Board, move: chess.Move) -> bool:
    """A repeated refusal supports occupancy, but a hidden pin is also possible."""
    return (
        board.occupied == board.kings | board.pawns
        and board.piece_type_at(move.from_square) == chess.PAWN
        and move.to_square - move.from_square == (8 if belief.color else -8)
        and chess.square_rank(move.to_square) == (6 if belief.color else 1)
        and belief.opponent_pawns[move.to_square] > 0.5
        and repeated_pawn_block(belief, move)
    )


def _contact_check(
    belief: BeliefState,
    board: chess.Board,
    moves: dict[str, chess.Move],
    scores: dict[str, ActionScore],
    shortlist: list[str],
) -> str | None:
    """Compare likely checks by the same major against one likely king."""
    lead = moves[shortlist[0]]
    top = scores[shortlist[0]]
    piece = board.piece_type_at(lead.from_square)
    if piece not in (chess.ROOK, chess.QUEEN) or top.check_probability < 0.5 or top.capture_probability >= 0.5:
        return None
    king = next((sq for sq, mass in enumerate(belief.opponent_king) if mass > 0.5), None)
    if king is None or mating_net_mass(belief, board, lead) > 0.5:
        return None
    distance = chess.square_manhattan_distance if piece == chess.ROOK else chess.square_distance
    for uci, move in moves.items():
        if move.from_square != lead.from_square or uci not in scores:
            continue
        target = move.to_square
        if distance(target, king) != 1:
            continue
        # A hidden blocker cannot interrupt our king's support. With
        # other defenders, require a near tie in the normal shortlist.
        if uci not in shortlist and not board.kings & chess.BB_KING_ATTACKS[target]:
            continue
        if scores[uci].legal_probability < 0.5 or scores[uci].check_probability < 0.5:
            continue
        # The net also rules out the enemy king taking an unsupported checker.
        if mating_net_mass(belief, board, move) > 0.5:
            return uci
    return None


def _rook_contact(
    belief: BeliefState,
    board: chess.Board,
    moves: dict[str, chess.Move],
    scores: dict[str, ActionScore],
) -> str | None:
    """Look for a queen and rook converging on a back-rank king."""
    lead = next(iter(moves))
    if not board.rooks or not board.queens or moves[lead].promotion or scores[lead].capture_probability >= 0.5:
        return None

    rank = chess.BB_RANK_7 if belief.color else chess.BB_RANK_2
    best = 1 / 64
    choice = None
    for uci, move in moves.items():
        source, target = move.from_square, move.to_square
        if not rank & chess.BB_SQUARES[target] or not board.queens & chess.BB_SQUARES[source]:
            continue
        score = scores.get(uci)
        king = target + (8 if belief.color else -8)
        mass = belief.opponent_king[king]
        if mass < 1 / 16 or score is None or score.score <= 0 or score.legal_probability < 0.5:
            continue

        # A queen directly in front of this king covers all its exits.
        # A rook must still prevent the king from taking the queen.
        rooks = board.attackers_mask(belief.color, target) & board.rooks
        for rook in chess.scan_forward(rooks):
            # Require two distinct lines. A hidden slider along a shared
            # line could both cut off the rook and take the queen.
            if chess.ray(rook, target) & chess.BB_SQUARES[source]:
                continue
            supported = score.legal_probability * path_clear_probability(belief, chess.between(rook, target))
            if supported < 0.5:
                continue
            value = supported * mass
            # On the king's file our slider would already give check unless
            # something blocked it. The queen must remove that blocker.
            if chess.BB_FILES[chess.square_file(target)] & (chess.BB_SQUARES[rook] | chess.BB_SQUARES[source]):
                value *= score.capture_probability
            if value > best:
                best, choice = value, uci
    if choice:
        latest = next((e for e in reversed(referee_events(belief)) if not e.is_status), None)
        if latest and latest.move_done and latest.ours is False:
            return choice
    return None


def _mating_net(
    belief: BeliefState,
    board: chess.Board,
    moves: dict[str, chess.Move],
    scores: dict[str, ActionScore],
) -> str | None:
    """Favor a likely check that also takes away every king escape."""
    side = belief.material_summary.get("black" if belief.color else "white")
    if not isinstance(side, dict) or side.get("pieces_remaining") != 2 or side.get("pawns_captured") != 7:
        return None
    # A hidden promotion can leave the pawn estimate on the last rank
    # before promotion. Require most of the estimate farther back.
    seventh = chess.BB_RANK_2 if belief.color else chess.BB_RANK_7
    advanced = sum(belief.opponent_pawns[sq] for sq in chess.scan_forward(seventh))
    if sum(belief.opponent_pawns) - advanced <= 0.5:
        return None
    choice = None
    best = 0.0
    for uci, move in moves.items():
        if (
            uci not in scores
            or scores[uci].legal_probability < 0.5
            or scores[uci].check_probability < 0.5
            or board.piece_type_at(move.from_square) not in (chess.ROOK, chess.QUEEN)
        ):
            continue
        mass = mating_net_mass(belief, board, move)
        if mass > best:
            best, choice = mass, uci
    return choice


def _promotion_probe(
    belief: BeliefState,
    board: chess.Board,
    moves: dict[str, chess.Move],
    scores: dict[str, ActionScore],
    first: str,
) -> str | None:
    """Try the least exposed diagonal before a straight queen promotion."""
    lead = moves[first]
    if lead.promotion != chess.QUEEN or chess.square_file(lead.from_square) != chess.square_file(lead.to_square):
        return None
    memory = turn_memory(belief, board, referee_events(belief), None)
    # Berkeley announces refusals. Only intervene on the first attempt.
    if memory.failed:
        return None

    # An accepted back-rank capture always takes a non-pawn. Compare the
    # expected number of attackers, which can exceed one (AI 2010, §5.2).
    choice = None
    best = float("inf")
    for uci, move in moves.items():
        if (
            move.from_square != lead.from_square
            or move.to_square == lead.to_square
            or move.promotion != chess.QUEEN
            or uci not in scores
            or scores[uci].legal_probability <= 0
            or uci[:4] in memory.recent
        ):
            continue
        risk = control_at(cleared_path(belief, board, move), project_move(board, move), move.to_square)
        if risk < best:
            best, choice = risk, uci
    return choice


def _capture_gain(board: chess.Board, move: chess.Move, score: ActionScore) -> float:
    # Capture and check scores already include acceptance. The promoted
    # piece is also the man that can be lost on the immediate reply.
    value = PIECE_VALUES[move.promotion or board.piece_type_at(move.from_square)]
    promotion = value - PIECE_VALUES[chess.PAWN] if move.promotion else 0.0
    exposure = score.exposed_piece_capture_probability * value
    tactical = max(0.0, score.capture_value) + score.check_pressure - score.legality_penalty
    return tactical + score.legal_probability * (promotion - exposure)


def _best_recapture(
    board: chess.Board,
    target: int,
    moves: dict[str, chess.Move],
    scores: dict[str, ActionScore],
    first: str,
) -> str | None:
    """Compare an immediate recapture with a pawn try or quieter plan."""
    lead = moves[first]
    if lead.promotion or lead.to_square == target or scores[first].check_probability >= 0.5:
        return None
    best = max(0.0, _capture_gain(board, lead, scores[first]))
    choice = None
    for uci, move in moves.items():
        if move.to_square != target or board.is_castling(move):
            continue
        score = scores.get(uci)
        if not score or score.legal_probability < 0.5 or score.capture_probability < 0.5:
            continue
        gain = _capture_gain(board, move, score)
        if gain > best:
            best, choice = gain, uci
    return choice


def _queen_recapture(
    belief: BeliefState,
    board: chess.Board,
    target: int,
    moves: dict[str, chess.Move],
    scores: dict[str, ActionScore],
) -> str | None:
    """Resolve a profitable exchange before a pawn push leaves the queen exposed."""
    first = next(iter(moves))
    lead = moves[first]
    if board.piece_type_at(lead.from_square) != chess.PAWN or first[0] != first[2]:
        return None
    # A refused attempt can change our view of the path to the capturer.
    # Let the updated search decide any retry.
    latest = next((e for e in reversed(referee_events(belief)) if not e.is_status), None)
    if not latest or not latest.move_done:
        return None
    choice = _best_recapture(board, target, moves, scores, first)
    if not choice:
        return None
    source = moves[choice].from_square
    if board.piece_type_at(source) != chess.QUEEN:
        return None
    # A pawn push can interpose or defend the queen. A king alone
    # cannot take back on a square that remains under attack.
    after = project_move(board, lead)
    if after.attackers_mask(belief.color, source) & ~after.kings:
        return None
    risk = control_at(cleared_path(belief, board, lead), after, source)
    if scores[choice].exposed_piece_capture_probability < risk:
        return choice
    return None


def _lighter_recapture(
    belief: BeliefState,
    board: chess.Board,
    event: RefereeEvent,
    moves: dict[str, chess.Move],
    scores: dict[str, ActionScore],
    first: str,
) -> str | None:
    """Compare ways to take the same man while keeping a major safe at home."""
    lead = moves[first]
    top = scores[first]
    if (
        lead.to_square != event.capture_square
        or chess.square_rank(lead.from_square) != (0 if belief.color else 7)
        or board.piece_type_at(lead.from_square) not in (chess.ROOK, chess.QUEEN)
        or top.check_probability >= 0.5
        or top.capture_probability < 0.5
    ):
        return None

    best = _capture_gain(board, lead, top)
    choice = None
    for uci, move in moves.items():
        if move.to_square != event.capture_square or move.promotion:
            continue
        piece = board.piece_type_at(move.from_square)
        if piece == chess.PAWN:
            diagonal = chess.square_file(move.from_square) != chess.square_file(move.to_square)
            if not diagonal or not event.minimum_pawn_tries:
                continue
        elif piece != chess.KNIGHT:
            # Stick to attacks without an intervening slider path.
            continue
        score = scores.get(uci)
        if not score or score.legal_probability < 0.5 or score.capture_probability < 0.5:
            continue
        gain = _capture_gain(board, move, score)
        if gain <= best:
            continue
        # The recapture removes a potential attacker but can also open
        # a new line to the rook or queen we would leave behind.
        after = project_move(board, move)
        # A king alone cannot take back on a defended square.
        if not after.attackers_mask(belief.color, lead.from_square) & ~after.kings:
            continue
        risk = control_at(cleared_path(belief, board, move), after, lead.from_square)
        if risk < top.exposed_piece_capture_probability:
            best, choice = gain, uci
    return choice


def _pawn_priority(
    belief: BeliefState,
    board: chess.Board,
    event: RefereeEvent,
    moves: dict[str, chess.Move],
    scores: dict[str, ActionScore],
    first: str,
) -> str | None:
    """Compare an announced pawn capture with quiet play or a Wild 16 queen recapture."""
    top = scores[first]
    lead = moves[first]

    recapture = lead.to_square == event.capture_square and top.capture_probability > 0
    targets = chess.BB_ALL
    if top.legal_probability > 0 and (
        top.capture_probability >= 0.5 or recapture or (top.check_probability >= 0.5 and not lead.promotion)
    ):
        if (
            belief.ruleset != "wild16"
            or not recapture
            or board.piece_type_at(lead.from_square) != chess.QUEEN
            or top.check_probability >= 0.5
        ):
            return first
        # Take the same man with a pawn when possible. After losing a pawn,
        # a costly queen recapture can also wait for a private try against
        # a potential defender whose attack cannot be blocked (AI 2010 §5.2).
        target = lead.to_square
        targets = chess.BB_SQUARES[target]
        if event.captured_kind == "PAWN" and _capture_gain(board, lead, top) < 0:
            targets |= chess.BB_PAWN_ATTACKS[belief.color][target] | chess.BB_KNIGHT_ATTACKS[target]

    memory = turn_memory(belief, board, referee_events(belief), event)
    # A positive hint guarantees a legal pawn capture somewhere. Charge
    # refusal cost when comparing routes, even when each one looks unlikely
    # in isolation. Keep the higher bar for displacing a straight promotion.
    best = (False, max(0.0, _capture_gain(board, lead, top)) if lead.promotion else float("-inf"))
    choice = first if targets != chess.BB_ALL else None
    for uci, move in moves.items():
        if (
            uci not in scores
            or scores[uci].legal_probability <= 0
            or uci[:4] in memory.failed
            or uci[:4] in memory.excluded_pawns
            or not targets & chess.BB_SQUARES[move.to_square]
            or scores[uci].capture_probability <= 0
            or board.piece_type_at(move.from_square) != chess.PAWN
            or chess.square_file(move.from_square) == chess.square_file(move.to_square)
            or (lead.promotion and not move.promotion)
        ):
            continue
        direct = targets != chess.BB_ALL and move.to_square == lead.to_square
        estimate = (direct, _capture_gain(board, move, scores[uci]))
        if estimate > best:
            best, choice = estimate, uci
    return choice


def _first(actions: tuple[str, ...], uci: str) -> tuple[str, ...]:
    index = actions.index(uci)
    return (uci, *actions[:index], *actions[index + 1 :])


def _promotion_defense(
    belief: BeliefState,
    board: chess.Board,
    king: int,
    event: RefereeEvent,
    actions: tuple[str, ...],
    moves: dict[str, chess.Move],
) -> tuple[str, ...]:
    """On the back rank, a diagonal check has just one adjacent source."""
    if chess.square_rank(king) != (0 if belief.color else 7) or event.checks not in (
        ("CHECK_LONG_DIAGONAL",), ("CHECK_SHORT_DIAGONAL",),
    ):
        return actions
    for target in chess.scan_forward(chess.BB_PAWN_ATTACKS[belief.color][king] & ~board.occupied):
        if check_direction(target, king) != event.checks[0]:
            continue
        lead = moves[actions[0]]
        if event.capture_square not in (None, target) or lead.to_square == target:
            return actions
        pawn, piece = belief.opponent_pawns[target], belief.opponent_pieces[target]
        # An evasion by the threatened major already moves it out of the fork.
        majors = (board.rooks | board.queens) & ~chess.BB_SQUARES[lead.from_square]
        fork = chess.BB_PAWN_ATTACKS[not belief.color][target] & majors
        if pawn < 0.5 and not (fork and pawn >= piece and pawn + piece >= 0.5):
            return actions

        # A distant slider would make the king step illegal. Only risk
        # another defender if promotion could also take a major piece.
        step = chess.Move(king, target).uci()
        if step in moves:
            return _first(actions, step)
        if fork:
            defenders = (uci for uci in actions if moves[uci].to_square == target)
            choice = min(
                defenders, key=lambda uci: PIECE_VALUES[board.piece_type_at(moves[uci].from_square)], default=None
            )
            if choice:
                return _first(actions, choice)
    return actions


def _can_evade(board: chess.Board, king: int, move: chess.Move, checks: tuple[str, ...]) -> bool:
    target = move.to_square
    if move.from_square == king:
        return chess.square_distance(king, target) == 1
    if len(checks) > 1 or checks == ("CHECK_DOUBLE",):
        return False
    if check_direction(target, king) in checks and not chess.between(king, target) & board.occupied:
        return True
    # The en passant target differs from the square of the checking pawn.
    if board.piece_type_at(move.from_square) == chess.PAWN and chess.square_rank(target) == (5 if board.turn else 2):
        captured = target + (-8 if board.turn else 8)
        return (
            abs(chess.square_file(move.from_square) - chess.square_file(target)) == 1
            and chess.BB_PAWN_ATTACKS[not board.turn][captured] & chess.BB_SQUARES[king] != 0
            and check_direction(captured, king) in checks
        )
    return False


def _goals(board: chess.Board, blockers: int) -> int:
    """Rate friendly connections and destinations reachable in concert.

    Gasparro appendix C awards activity for each shared destination. The
    PlanExtractor goal list is unpublished except for RookToRook = 4 (§5.3).
    """
    cover = [0] * 7
    occupied = board.occupied | blockers
    for sq in chess.scan_forward(board.occupied & ~board.kings):
        piece = board.piece_type_at(sq)
        if piece in (chess.PAWN, chess.KNIGHT):
            cover[piece] |= board.attacks_mask(sq)
        else:
            if piece in (chess.BISHOP, chess.QUEEN):
                cover[piece] |= chess.BB_DIAG_ATTACKS[sq][occupied & chess.BB_DIAG_MASKS[sq]]
            if piece in (chess.ROOK, chess.QUEEN):
                cover[piece] |= chess.BB_FILE_ATTACKS[sq][occupied & chess.BB_FILE_MASKS[sq]]
                cover[piece] |= chess.BB_RANK_ATTACKS[sq][occupied & chess.BB_RANK_MASKS[sq]]
    pawns, knights, bishops, rooks, queens = cover[1:6]
    return (
        4 * bool(rooks & board.rooks)
        + 2 * bool(rooks & board.queens)
        + bool((bishops | knights) & board.queens)
        + bool(knights & board.bishops)
        + bool(bishops & board.knights)
        + bool(pawns & board.bishops)
        + bool(pawns & board.knights)
        + bool(pawns & board.pawns)
        + (bishops & knights & ~occupied).bit_count()
        + (bishops & rooks & ~occupied).bit_count()
        + (bishops & queens & ~occupied).bit_count()
        + (rooks & queens & ~occupied).bit_count()
    )
