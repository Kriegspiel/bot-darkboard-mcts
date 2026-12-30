import json

from darkboard_mcts.benchmarking import generate_benchmark_report
from darkboard_mcts.local_benchmark import DEFAULT_RANDOM_USERNAME
from darkboard_mcts.local_benchmark import DEFAULT_SELF_USERNAME
from darkboard_mcts.local_benchmark import main
from darkboard_mcts.local_benchmark import play_local_game
from darkboard_mcts.local_benchmark import PlayerSpec
from darkboard_mcts.local_benchmark import run_benchmark_games


def test_local_benchmark_generates_completed_wild16_archive_records() -> None:
    bot = PlayerSpec("darkboardmcts", "darkboard", "bot123")
    random = PlayerSpec("randobot", "random", "random123")

    record = play_local_game(
        game_code="TEST001",
        benchmark_bot=bot,
        white=bot,
        black=random,
        seed=7,
        time_budget_seconds=0.0,
        mcts_max_iterations=1,
        selection_rule="visits",
        engine_commit="engine123",
        max_plies=2,
    )

    assert record["state"] == "completed"
    assert record["rule_variant"] == "wild16"
    assert record["benchmark"]["collection_method"] == "local_ks_game_wild16"
    assert record["benchmark"]["bot_commit"] == "bot123"
    assert record["benchmark"]["opponent_commit"] == "random123"
    assert record["engine_state"]["game_state"]["white_scoresheet"]["moves_own"]


def test_run_benchmark_games_builds_manifest_and_reportable_self_matchup() -> None:
    records, manifest = run_benchmark_games(
        games_per_matchup=1,
        bot_commit="bot123",
        random_commit="random123",
        simple_commit="simple123",
        engine_commit="engine123",
        seed=11,
        matchups=(DEFAULT_RANDOM_USERNAME, DEFAULT_SELF_USERNAME),
        time_budget_seconds=0.0,
        mcts_max_iterations=1,
        max_plies=2,
    )

    assert len(records) == 2
    assert [row["opponent"] for row in manifest["required_matchups"]] == ["randobot", "darkboardmcts-self"]

    report = generate_benchmark_report(records, manifest=manifest)
    assert report["coverage"]["complete"] is True
    assert report["overall"]["games"] == 2
    assert {row["opponent"] for row in report["matchups"]} == {"randobot", "darkboardmcts-self"}


def test_local_benchmark_cli_streams_records_and_progress(tmp_path, capsys) -> None:
    archive_path = tmp_path / "archive.jsonl"
    manifest_path = tmp_path / "manifest.json"

    exit_code = main(
        [
            str(archive_path),
            "--manifest-output",
            str(manifest_path),
            "--games-per-matchup",
            "1",
            "--matchups",
            "randobot",
            "--time-budget-seconds",
            "0",
            "--mcts-max-iterations",
            "1",
            "--max-plies",
            "2",
            "--progress-every",
            "1",
        ]
    )

    assert exit_code == 0
    records = [json.loads(line) for line in archive_path.read_text().splitlines()]
    assert len(records) == 1
    assert json.loads(manifest_path.read_text())["required_matchups"][0]["target_games"] == 1
    assert '"completed_records": 1' in capsys.readouterr().out


def test_projection_redacts_private_attempts_and_keeps_public_check_and_status():
    from darkboard_mcts.local_benchmark import _viewer_referee_log

    records = [
        {"ply": 1, "color": "white", "uci": "e2e4", "move_done": True},
        {"ply": 2, "color": "black", "uci": "a7a4", "move_done": False},
        {
            "ply": 3,
            "color": "black",
            "uci": "b8c6",
            "move_done": True,
            "checks": ["CHECK_FILE", "CHECK_KNIGHT"],
            "next_turn_pawn_tries": 2,
        },
        {"ply": 4, "color": "white", "uci": "e4d5", "move_done": False},
    ]
    white = _viewer_referee_log(records, viewer_color="white")
    black = _viewer_referee_log(records, viewer_color="black")
    assert [r["ply"] for r in white] == [1, 2, 3]
    assert [r["ply"] for r in black] == [1, 2, 2]
    assert "a7a4" not in str(white) and "b8c6" not in str(white)
    assert "e4d5" not in str(black) and "e2e4" not in str(black)
    assert white[-1]["move_uci"] == "e4d5"
    assert white[1]["checks"] == ["CHECK_FILE", "CHECK_KNIGHT"]
    assert white[1]["next_turn_pawn_tries"] == 2
    assert white == _viewer_referee_log([records[0], *records[2:]], viewer_color="white")


def test_local_heuristic_keeps_alternatives_when_priority_attempt_is_rejected():
    import random
    from darkboard_mcts.local_benchmark import _simple_heuristic_attempts

    state = {
        "your_color": "white",
        "allowed_moves": ["e7e8q", "a2a3", "d2c3"],
        "referee_log": [{"color": "black", "capture_square": "c3"}],
    }
    actions = _simple_heuristic_attempts(state, rng=random.Random(3))
    assert actions[0] == "d2c3"
    assert sorted(actions) == sorted(state["allowed_moves"])
    state["referee_log"].append({"color": "black", "move_done": True})
    assert _simple_heuristic_attempts(state, rng=random.Random(3))[0] == "e7e8q"


def test_direct_local_game_honors_explicit_search_config_without_mutating_env(monkeypatch):
    from darkboard_mcts import local_benchmark as local
    from darkboard_mcts.mcts import MCTSConfig

    seen = []

    def rank(belief, *, config):
        seen.append(config)
        return ("e2e4",)

    monkeypatch.setenv("DARKBOARD_MCTS_SELECTION_RULE", "value")
    monkeypatch.setattr(local, "ranked_actions", rank)
    bot = PlayerSpec("darkboardmcts", "darkboard")
    row = play_local_game(
        game_code="CONFIG",
        benchmark_bot=bot,
        white=bot,
        black=PlayerSpec("randobot", "random"),
        seed=42,
        time_budget_seconds=0.2,
        mcts_max_iterations=17,
        selection_rule="visits",
        engine_commit=None,
        max_plies=1,
    )
    assert seen == [MCTSConfig(seed=42, time_budget_seconds=0.2, max_iterations=17, selection_rule="visits")]
    assert MCTSConfig.from_env().selection_rule == "value"
    assert row["benchmark"]["runner_version"] == 2
