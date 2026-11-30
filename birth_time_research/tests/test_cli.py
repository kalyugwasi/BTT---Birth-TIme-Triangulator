"""Tests for the CLI interface."""

import json
from pathlib import Path
import pytest

from birth_time_research.interface.cli import main


class TestCLI:
    """Test CLI commands, argument parsing, error handling, and file output."""

    def test_cli_help(self, capsys):
        with pytest.raises(SystemExit) as exc_info:
            main(["--help"])
        assert exc_info.value.code == 0
        captured = capsys.readouterr()
        assert "Birth Time Research" in captured.out

    def test_cli_no_args_prints_help(self, capsys):
        code = main([])
        assert code == 0
        captured = capsys.readouterr()
        assert "Birth Time Research" in captured.out

    def test_cli_generate_success(self, capsys):
        code = main([
            "generate",
            "--date", "1990-05-15",
            "--start-time", "10:00",
            "--end-time", "12:00",
            "--timezone", "Asia/Kolkata",
            "--lat", "28.6139",
            "--lon", "77.2090",
        ])
        assert code == 0
        captured = capsys.readouterr()
        assert "Candidate Count:    120 (Strictly unique: True)" in captured.out
        assert "Interval Start:" in captured.out
        assert "Interval End:" in captured.out

    def test_cli_generate_json_output(self, tmp_path: Path):
        output_file = tmp_path / "candidates.json"
        code = main([
            "generate",
            "--date", "1988-11-20",
            "--start-time", "08:30:00",
            "--end-time", "10:30:00",
            "--timezone", "+05:30",
            "--count", "120",
            "--output", str(output_file),
        ])
        assert code == 0
        assert output_file.exists()

        with open(output_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        assert data["num_candidates"] == 120
        assert len(data["candidates"]) == 120
        # Check uniqueness in JSON
        assert len(set(data["candidates"])) == 120
        assert data["candidates"][0].startswith("1988-11-20T08:30:00")
        assert data["candidates"][-1].startswith("1988-11-20T10:30:00")

    def test_cli_invalid_date_error(self, capsys):
        code = main([
            "generate",
            "--date", "not-a-date",
            "--start-time", "10:00",
            "--end-time", "12:00",
            "--timezone", "UTC",
        ])
        assert code == 1
        captured = capsys.readouterr()
        assert "Error: Invalid date format" in captured.err

    def test_cli_start_after_end_error(self, capsys):
        code = main([
            "generate",
            "--date", "1990-01-01",
            "--start-time", "14:00",
            "--end-time", "12:00",
            "--timezone", "UTC",
        ])
        assert code == 1
        captured = capsys.readouterr()
        assert "must be strictly before" in captured.err

    def test_cli_invalid_timezone_error(self, capsys):
        code = main([
            "generate",
            "--date", "1990-01-01",
            "--start-time", "10:00",
            "--end-time", "12:00",
            "--timezone", "NonExistent/Zone",
        ])
        assert code == 1
        captured = capsys.readouterr()
        assert "Unknown timezone" in captured.err

    def test_cli_calculate_charts_success(self, capsys):
        code = main([
            "generate",
            "--date", "1990-05-15",
            "--start-time", "14:00",
            "--end-time", "16:00",
            "--timezone", "Asia/Kolkata",
            "--lat", "28.6139",
            "--lon", "77.2090",
            "--count", "120",
            "--calculate-charts",
        ])
        assert code == 0
        captured = capsys.readouterr()
        assert "Calculating 120 astrological charts with PyJHora..." in captured.out
        assert "Astrological Chart Summary (PyJHora):" in captured.out
        assert "Calculated Charts:  120" in captured.out
        assert "Lagna Signs Spanned:" in captured.out

    def test_cli_interactive_mode(self, monkeypatch, capsys):
        inputs = iter([
            "Research-Subj-1",           # Subject ID
            "Jaipur, Rajasthan, India", # Birthplace
            "2003-05-14",               # Date of birth
            "26.9124",                  # Latitude
            "75.7873",                  # Longitude
            "Asia/Kolkata",             # Timezone
            "21:00:00",                 # Earliest time
            "22:00:00",                 # Latest time
            "y",                        # Inclusive endpoints
            "y",                        # Calculate charts
            "y",                        # Save to database
            "",                         # Output path (skip)
        ])
        monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

        code = main(["interactive"])
        assert code == 0
        captured = capsys.readouterr()
        assert "BIRTH TIME RECTIFICATION ENGINE - NEW RESEARCH EXPERIMENT" in captured.out
        assert "Candidate Count:    120" in captured.out
        assert "Astrological Chart Summary (PyJHora):" in captured.out
        assert "Calculated Charts:  120" in captured.out

    def test_cli_reset_db(self, tmp_path, capsys):
        test_db = tmp_path / "reset_test.db"
        # Reset DB command with --yes
        code = main(["--db", str(test_db), "reset-db", "--yes"])
        assert code == 0
        captured = capsys.readouterr()
        assert "Database reset successfully" in captured.out
        assert test_db.exists()

    def test_cli_list_edit_delete_events(self, tmp_path, capsys):
        from birth_time_research.data.db import create_experiment, save_event
        test_db = tmp_path / "event_ops.db"
        exp_id = create_experiment(
            subject_id="EvTest",
            date_of_birth="2000-01-01",
            latitude=20.0,
            longitude=75.0,
            timezone="UTC",
            earliest_time="10:00:00",
            latest_time="11:00:00",
            db_path=test_db,
        )

        ev_id = save_event(exp_id, "Career Change", "2022-01-15", description="Old job", db_path=test_db)

        # 1. list-events
        code = main(["--db", str(test_db), "list-events", "--experiment-id", str(exp_id)])
        assert code == 0
        captured = capsys.readouterr()
        assert "Career Change" in captured.out
        assert "Old job" in captured.out

        # 2. edit-event via flags
        code = main([
            "--db", str(test_db),
            "edit-event",
            "--event-id", str(ev_id),
            "--date", "2022-02-01",
            "--desc", "New promotion",
            "--weight", "1.5",
        ])
        assert code == 0
        captured = capsys.readouterr()
        assert "[Updated] Event" in captured.out
        assert "New promotion" in captured.out

        # 3. delete-event with --yes
        code = main(["--db", str(test_db), "delete-event", "--event-id", str(ev_id), "--yes"])
        assert code == 0
        captured = capsys.readouterr()
        assert "[Deleted] Event" in captured.out
