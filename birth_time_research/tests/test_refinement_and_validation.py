"""Tests for interval refinement, validation reports, and baselines (Phases 5 & 6)."""

from pathlib import Path
import pytest

from birth_time_research.data.db import (
    create_experiment,
    get_candidate_charts,
    get_candidate_scores,
    get_experiment,
    init_db,
    save_candidate_charts,
    save_candidate_scores,
    save_event,
)
from birth_time_research.engine.chart_generator import generate_candidate_charts
from birth_time_research.engine.time_search import generate_candidate_times, parse_datetime_with_tz
from birth_time_research.events.event_schema import LifeEvent
from birth_time_research.events.event_scoring import CandidateScore, score_all_candidates
from birth_time_research.experiments.refinement import (
    CandidateRegion,
    create_refined_experiment,
    identify_high_scoring_regions,
)
from birth_time_research.experiments.reports import format_research_report
from birth_time_research.experiments.validation import validate_experiment
from birth_time_research.interface.cli import main


@pytest.fixture
def setup_experiment(tmp_path: Path):
    db_file = tmp_path / "research_phase56.db"
    init_db(db_file)

    exp_id = create_experiment(
        subject_id="TEST-SUBJ",
        date_of_birth="1990-05-15",
        latitude=28.6139,
        longitude=77.2090,
        timezone="Asia/Kolkata",
        earliest_time="14:00:00",
        latest_time="16:00:00",
        db_path=db_file,
    )

    # Generate 120 candidate charts
    start = parse_datetime_with_tz("1990-05-15", "14:00:00", "Asia/Kolkata")
    end = parse_datetime_with_tz("1990-05-15", "16:00:00", "Asia/Kolkata")
    times = generate_candidate_times(start, end, num_candidates=120)
    charts = generate_candidate_charts(times, 28.6139, 77.2090)
    save_candidate_charts(exp_id, charts, db_file)

    # Add training events
    save_event(exp_id, "Marriage", "2016-01-15", description="Marriage in Delhi", is_training=True, db_path=db_file)
    save_event(exp_id, "Career Change", "2019-07-01", description="Director promotion", is_training=True, db_path=db_file)

    # Add held-out validation event
    save_event(exp_id, "Education", "2011-06-15", description="Masters Graduation", is_training=False, db_path=db_file)

    return db_file, exp_id


class TestRefinement:
    """Test candidate ranking, region detection, and child experiment refinement."""

    def test_identify_high_scoring_regions(self, setup_experiment):
        db_file, exp_id = setup_experiment
        charts = get_candidate_charts(exp_id, db_file)

        # Mock scores with two distinct peaks
        scores = []
        for i in range(1, 121):
            sc = 1.0
            if 20 <= i <= 25:
                sc = 6.0
            elif 80 <= i <= 85:
                sc = 8.5
            scores.append(CandidateScore(i, sc, {}, [], [], []))

        regions = identify_high_scoring_regions(scores, charts, top_k_regions=3)
        assert len(regions) >= 2
        # Peak region should be identified around candidate 80-85
        peak_ids = [r.peak_candidate_id for r in regions]
        assert any(80 <= pid <= 85 for pid in peak_ids)

    def test_create_refined_experiment_preserves_parent(self, setup_experiment):
        db_file, parent_id = setup_experiment

        child_id = create_refined_experiment(
            parent_experiment_id=parent_id,
            start_time="14:30:00",
            end_time="15:00:00",
            candidate_count=120,
            db_path=db_file,
        )

        assert child_id != parent_id
        child_exp = get_experiment(child_id, db_file)
        assert child_exp["parent_experiment_id"] == parent_id
        assert child_exp["earliest_time"] == "14:30:00"
        assert child_exp["latest_time"] == "15:00:00"

        # Parent experiment remains intact
        parent_exp = get_experiment(parent_id, db_file)
        assert parent_exp["id"] == parent_id

        # 120 new charts generated for child
        child_charts = get_candidate_charts(child_id, db_file)
        assert len(child_charts) == 120
        assert child_charts[0]["birth_time_local"].startswith("14:30")
        assert child_charts[-1]["birth_time_local"].startswith("15:00")


class TestValidationAndReports:
    """Test empirical validation against random baselines and report generation."""

    def test_validate_experiment_runs_successfully(self, setup_experiment):
        db_file, exp_id = setup_experiment
        summary = validate_experiment(exp_id, num_random_samples=30, db_path=db_file)

        assert summary.experiment_id == exp_id
        assert summary.total_training_events == 2
        assert summary.total_validation_events == 1
        assert summary.random_sample_size == 30
        assert isinstance(summary.is_reliable, bool)
        assert len(summary.verdict) > 0
        assert len(summary.candidate_regions) > 0

    def test_format_research_report(self, setup_experiment):
        db_file, exp_id = setup_experiment
        report_text = format_research_report(exp_id, db_path=db_file)

        assert "BIRTH TIME RECTIFICATION RESEARCH ENGINE - EXPERIMENT REPORT" in report_text
        assert f"Experiment ID:       #{exp_id}" in report_text
        assert "TOP 10 CANDIDATE BIRTH TIMES" in report_text
        assert "EMPIRICAL VALIDATION & BASELINE COMPARISON" in report_text
        assert "RESEARCH DISCLAIMER" in report_text


class TestCLIIntegrationPhases3To6:
    """Test end-to-end CLI commands across database, scoring, refinement, and validation."""

    def test_cli_add_event_and_score(self, setup_experiment, capsys):
        db_file, exp_id = setup_experiment

        # 1. Add event via CLI with --db
        code = main([
            "--db", str(db_file),
            "add-event",
            "--experiment-id", str(exp_id),
            "--type", "Relocation",
            "--date", "2014-08-20",
            "--desc", "Moved to Mumbai",
        ])
        assert code == 0

        # 2. Score experiment
        code = main(["--db", str(db_file), "score", "--experiment-id", str(exp_id)])
        assert code == 0
        captured = capsys.readouterr()
        assert "CANDIDATE RANKING" in captured.out
        assert "IDENTIFIED HIGH-SCORING CANDIDATE REGIONS" in captured.out

        # 3. Validate experiment
        code = main(["--db", str(db_file), "validate", "--experiment-id", str(exp_id), "--samples", "20"])
        assert code == 0
        captured = capsys.readouterr()
        assert "EMPIRICAL VALIDATION & BASELINE COMPARISON" in captured.out
