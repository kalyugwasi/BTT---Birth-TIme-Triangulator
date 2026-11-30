"""Tests for SQLite persistence and machine-readable exports (Phase 3)."""

import csv
import json
from pathlib import Path
import pytest

from birth_time_research.data.db import (
    create_experiment,
    export_experiment_csv,
    export_experiment_json,
    get_candidate_charts,
    get_candidate_scores,
    get_events,
    get_experiment,
    init_db,
    list_experiments,
    save_candidate_charts,
    save_candidate_scores,
    save_event,
)
from birth_time_research.engine.chart_generator import generate_candidate_charts
from birth_time_research.engine.time_search import generate_candidate_times, parse_datetime_with_tz


@pytest.fixture
def temp_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "test_research.db"
    init_db(db_file)
    return db_file


@pytest.fixture
def sample_charts():
    start = parse_datetime_with_tz("1990-05-15", "14:00:00", "Asia/Kolkata")
    end = parse_datetime_with_tz("1990-05-15", "14:10:00", "Asia/Kolkata")
    times = generate_candidate_times(start, end, num_candidates=5)
    return generate_candidate_charts(times, 28.6139, 77.2090)


class TestDatabaseOperations:
    """Test SQLite experiment creation, candidate charts, events, and score storage."""

    def test_create_and_get_experiment(self, temp_db: Path):
        exp_id = create_experiment(
            subject_id="SUBJ-999",
            date_of_birth="1990-05-15",
            latitude=28.6139,
            longitude=77.2090,
            timezone="Asia/Kolkata",
            earliest_time="14:00:00",
            latest_time="16:00:00",
            birthplace="New Delhi, India",
            notes="Initial calibration run",
            db_path=temp_db,
        )
        assert exp_id > 0

        exp = get_experiment(exp_id, temp_db)
        assert exp is not None
        assert exp["subject_id"] == "SUBJ-999"
        assert exp["date_of_birth"] == "1990-05-15"
        assert exp["latitude"] == 28.6139
        assert exp["birthplace"] == "New Delhi, India"
        assert exp["parent_experiment_id"] is None

        exps = list_experiments(temp_db)
        assert len(exps) == 1

    def test_delete_experiment(self, temp_db: Path):
        from birth_time_research.data.db import delete_experiment
        exp_id = create_experiment(
            subject_id="DEL-TEST",
            date_of_birth="2000-01-01",
            latitude=20.0,
            longitude=75.0,
            timezone="UTC",
            earliest_time="10:00:00",
            latest_time="11:00:00",
            db_path=temp_db,
        )
        assert get_experiment(exp_id, temp_db) is not None
        deleted = delete_experiment(exp_id, temp_db)
        assert deleted is True
        assert get_experiment(exp_id, temp_db) is None

    def test_save_and_retrieve_candidate_charts(self, temp_db: Path, sample_charts):
        exp_id = create_experiment(
            subject_id="SUBJ-01",
            date_of_birth="1990-05-15",
            latitude=28.6139,
            longitude=77.2090,
            timezone="Asia/Kolkata",
            earliest_time="14:00:00",
            latest_time="14:10:00",
            db_path=temp_db,
        )

        count = save_candidate_charts(exp_id, sample_charts, temp_db)
        assert count == len(sample_charts)

        retrieved = get_candidate_charts(exp_id, temp_db)
        assert len(retrieved) == len(sample_charts)
        assert retrieved[0]["candidate_id"] == 1
        assert "chart_data" in retrieved[0]
        assert "Lagna" in retrieved[0]["chart_data"]["divisional_charts"]["D1"]
        assert "D60" in retrieved[0]["chart_data"]["divisional_charts"]

    def test_save_and_retrieve_events(self, temp_db: Path):
        exp_id = create_experiment(
            subject_id="SUBJ-02",
            date_of_birth="1990-05-15",
            latitude=28.6139,
            longitude=77.2090,
            timezone="Asia/Kolkata",
            earliest_time="14:00:00",
            latest_time="16:00:00",
            db_path=temp_db,
        )

        ev1 = save_event(exp_id, "Marriage", "2018-12-10", description="Wedding in Delhi", is_training=True, db_path=temp_db)
        ev2 = save_event(exp_id, "Career Change", "2021-06-01", description="Promoted to VP", is_training=False, db_path=temp_db)

        all_events = get_events(exp_id, db_path=temp_db)
        assert len(all_events) == 2

        train_events = get_events(exp_id, is_training=True, db_path=temp_db)
        assert len(train_events) == 1
        assert train_events[0]["event_type"] == "Marriage"

        val_events = get_events(exp_id, is_training=False, db_path=temp_db)
        assert len(val_events) == 1

    def test_update_and_delete_events(self, temp_db: Path):
        from birth_time_research.data.db import get_event_by_id, update_event, delete_event

        exp_id = create_experiment(
            subject_id="SUBJ-03",
            date_of_birth="1990-05-15",
            latitude=28.6139,
            longitude=77.2090,
            timezone="Asia/Kolkata",
            earliest_time="14:00:00",
            latest_time="16:00:00",
            db_path=temp_db,
        )

        ev_id = save_event(exp_id, "Education", "2015-05-20", description="Graduation", is_training=True, db_path=temp_db)
        ev = get_event_by_id(ev_id, db_path=temp_db)
        assert ev is not None
        assert ev["event_type"] == "Education"

        # Update event
        updated = update_event(
            event_id=ev_id,
            event_date="2015-06-01",
            description="Graduation with Honors",
            is_training=False,
            weight=1.5,
            db_path=temp_db,
        )
        assert updated is True

        ev_up = get_event_by_id(ev_id, db_path=temp_db)
        assert ev_up["event_date"] == "2015-06-01"
        assert ev_up["description"] == "Graduation with Honors"
        assert ev_up["is_training"] is False
        assert ev_up["weight"] == 1.5

        # Delete event
        deleted = delete_event(ev_id, db_path=temp_db)
        assert deleted is True
        assert get_event_by_id(ev_id, db_path=temp_db) is None

    def test_save_and_retrieve_scores(self, temp_db: Path, sample_charts):
        exp_id = create_experiment(
            subject_id="SUBJ-03",
            date_of_birth="1990-05-15",
            latitude=28.6139,
            longitude=77.2090,
            timezone="Asia/Kolkata",
            earliest_time="14:00:00",
            latest_time="14:10:00",
            db_path=temp_db,
        )
        save_candidate_charts(exp_id, sample_charts, temp_db)

        scores = [
            {"candidate_id": 1, "total_score": 4.5, "breakdown": {"matched": 3}},
            {"candidate_id": 2, "total_score": 7.0, "breakdown": {"matched": 5}},
        ]
        save_candidate_scores(exp_id, scores, "training", temp_db)

        retrieved_scores = get_candidate_scores(exp_id, "training", temp_db)
        assert len(retrieved_scores) == 2
        # Ranked descending by total_score
        assert retrieved_scores[0]["candidate_id"] == 2
        assert retrieved_scores[0]["total_score"] == 7.0
        assert retrieved_scores[1]["candidate_id"] == 1

    def test_export_json_and_csv(self, temp_db: Path, sample_charts, tmp_path: Path):
        exp_id = create_experiment(
            subject_id="SUBJ-04",
            date_of_birth="1990-05-15",
            latitude=28.6139,
            longitude=77.2090,
            timezone="Asia/Kolkata",
            earliest_time="14:00:00",
            latest_time="14:10:00",
            db_path=temp_db,
        )
        save_candidate_charts(exp_id, sample_charts, temp_db)
        save_event(exp_id, "Marriage", "2018-12-10", description="Wedding", is_training=True, db_path=temp_db)

        json_out = tmp_path / "exp_export.json"
        csv_out = tmp_path / "exp_export.csv"

        export_experiment_json(exp_id, json_out, temp_db)
        export_experiment_csv(exp_id, csv_out, temp_db)

        assert json_out.exists()
        assert csv_out.exists()

        with open(json_out, "r", encoding="utf-8") as f:
            j_data = json.load(f)
        assert j_data["experiment"]["id"] == exp_id
        assert len(j_data["candidate_charts"]) == len(sample_charts)

        with open(csv_out, "r", encoding="utf-8") as f:
            reader = list(csv.DictReader(f))
        assert len(reader) == len(sample_charts)
        assert "candidate_id" in reader[0]
        assert "lagna_sign_name" in reader[0]
