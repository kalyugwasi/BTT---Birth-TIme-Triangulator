"""Unit and integration tests for Phase 7: Local AI Event Classification."""

import json
from unittest.mock import MagicMock, patch
import pytest

from birth_time_research.events.ai_classifier import (
    AIClassificationResult,
    OllamaClient,
    OllamaServiceError,
    classify_event_text,
    extract_json_from_text,
    validate_and_normalize_classification,
)
from birth_time_research.events.event_schema import EventType
from birth_time_research.interface.cli import main
from birth_time_research.data.db import init_db, create_experiment, get_events


class TestJSONExtraction:
    """Test extracting JSON from diverse LLM text outputs."""

    def test_extract_clean_json(self):
        raw = '{"event_type": "Marriage", "event_date": "2020-01-15", "description": "Wedding", "confidence": 0.95}'
        res = extract_json_from_text(raw)
        assert res["event_type"] == "Marriage"
        assert res["event_date"] == "2020-01-15"

    def test_extract_json_markdown_fences(self):
        raw = '```json\n{"event_type": "Education", "event_date": "2022-06-20", "description": "Graduation", "confidence": 0.9}\n```'
        res = extract_json_from_text(raw)
        assert res["event_type"] == "Education"

    def test_extract_json_surrounding_prose(self):
        raw = 'Here is the classified event:\n\n{"event_type": "Career Change", "event_date": "2023-09-01", "description": "Promotion", "confidence": 0.85}\n\nHope this helps!'
        res = extract_json_from_text(raw)
        assert res["event_type"] == "Career Change"
        assert res["event_date"] == "2023-09-01"

    def test_invalid_json_raises_value_error(self):
        with pytest.raises(ValueError):
            extract_json_from_text("This is not JSON at all")


class TestClassificationNormalization:
    """Test schema validation, anti-hallucination guardrails, and date constraints."""

    def test_valid_normalization(self):
        data = {
            "event_type": "marriage",
            "event_date": "2024-05-10",
            "description": "Wedding ceremony in Mumbai",
            "confidence": 0.98,
            "clarification_needed": False,
        }
        norm = validate_and_normalize_classification(data, raw_response="", model_name="lfm2.5:8b")
        assert norm.event_type == EventType.MARRIAGE.value
        assert norm.event_date == "2024-05-10"
        assert norm.clarification_needed is False

    def test_missing_date_flags_clarification(self):
        # When date is missing, model must flag clarification and not invent a date
        data = {
            "event_type": "Career Change",
            "event_date": None,
            "description": "Started new job in autumn",
            "confidence": 0.7,
            "clarification_needed": False,
        }
        norm = validate_and_normalize_classification(data, raw_response="", model_name="lfm2.5:8b")
        assert norm.clarification_needed is True
        assert norm.event_date is None
        assert "exact date" in norm.clarification_prompt.lower()

    def test_invalid_date_format_flags_clarification(self):
        # Partial date like "2022-06" or "May 2022" should trigger clarification
        data = {
            "event_type": "Relocation",
            "event_date": "June 2022",
            "description": "Moved to London",
            "confidence": 0.8,
        }
        norm = validate_and_normalize_classification(data, raw_response="", model_name="lfm2.5:8b")
        assert norm.clarification_needed is True
        assert norm.event_date is None

    def test_unrecognized_event_type_maps_to_other(self):
        data = {
            "event_type": "Crypto Trading Win",
            "event_date": "2021-11-05",
            "description": "Won money",
        }
        norm = validate_and_normalize_classification(data, raw_response="", model_name="lfm2.5:8b")
        assert norm.event_type == EventType.OTHER.value


class TestOllamaClientMocking:
    """Test Ollama client handling of responses, offline errors, and model selection."""

    def test_offline_ollama_raises_service_error(self):
        client = OllamaClient(host="http://127.0.0.1:99999", timeout=0.1)
        with pytest.raises(OllamaServiceError):
            client.list_models()

    @patch("urllib.request.urlopen")
    def test_classify_event_text_mocked_success(self, mock_urlopen):
        # When model is None, client calls /api/tags to discover models, then /api/generate
        mock_tags_resp = MagicMock()
        mock_tags_resp.__enter__.return_value = mock_tags_resp
        mock_tags_resp.read.return_value = json.dumps({"models": [{"name": "lfm2.5:8b"}]}).encode("utf-8")
        mock_tags_resp.status = 200

        mock_gen_resp = MagicMock()
        mock_gen_resp.__enter__.return_value = mock_gen_resp
        mock_gen_resp.read.return_value = json.dumps({
            "response": json.dumps({
                "event_type": "Education",
                "event_date": "2021-07-15",
                "description": "Graduated with B.Tech degree",
                "confidence": 0.95,
                "clarification_needed": False,
                "clarification_prompt": None,
            })
        }).encode("utf-8")

        mock_urlopen.side_effect = [mock_tags_resp, mock_gen_resp]

        res = classify_event_text("I graduated with my B.Tech degree on 2021-07-15")
        assert res.event_type == "Education"
        assert res.event_date == "2021-07-15"
        assert res.confidence == 0.95
        assert res.clarification_needed is False


class TestCLIIntegrationPhase7:
    """Test CLI add-event with --ai, user confirmation, and cancellation."""

    @pytest.fixture
    def test_db(self, tmp_path):
        db_file = tmp_path / "test_research.db"
        init_db(db_file)
        exp_id = create_experiment(
            subject_id="Subj-AI",
            date_of_birth="2000-01-01",
            birthplace="Delhi",
            latitude=28.6139,
            longitude=77.2090,
            timezone="Asia/Kolkata",
            earliest_time="12:00:00",
            latest_time="13:00:00",
            candidate_count=120,
            db_path=db_file,
        )
        return db_file, exp_id

    @patch("birth_time_research.interface.cli.classify_event_text")
    def test_cli_add_event_ai_confirmed(self, mock_classify, test_db, monkeypatch):
        db_path, exp_id = test_db
        mock_classify.return_value = AIClassificationResult(
            event_type="Marriage",
            event_date="2025-01-10",
            description="Wedding ceremony in Delhi",
            confidence=0.96,
            clarification_needed=False,
            model_used="lfm2.5:8b",
        )

        # Simulate user pressing 'y' to confirm
        monkeypatch.setattr("builtins.input", lambda _: "y")

        exit_code = main([
            "add-event",
            "--experiment-id", str(exp_id),
            "--ai", "Got married on 2025-01-10 in Delhi",
            "--db", str(db_path),
        ])
        assert exit_code == 0

        saved = get_events(exp_id, db_path=db_path)
        assert len(saved) == 1
        assert saved[0]["event_type"] == "Marriage"
        assert saved[0]["event_date"] == "2025-01-10"
        assert saved[0]["description"] == "Wedding ceremony in Delhi"

    @patch("birth_time_research.interface.cli.classify_event_text")
    def test_cli_add_event_ai_cancelled(self, mock_classify, test_db, monkeypatch):
        db_path, exp_id = test_db
        mock_classify.return_value = AIClassificationResult(
            event_type="Relocation",
            event_date="2024-03-01",
            description="Relocated to Berlin",
            confidence=0.92,
            clarification_needed=False,
            model_used="lfm2.5:8b",
        )

        # Simulate user pressing 'n' to cancel
        monkeypatch.setattr("builtins.input", lambda _: "n")

        exit_code = main([
            "add-event",
            "--experiment-id", str(exp_id),
            "--ai", "Moved to Berlin on 2024-03-01",
            "--db", str(db_path),
        ])
        assert exit_code == 0

        saved = get_events(exp_id, db_path=db_path)
        assert len(saved) == 0  # Cancelled, nothing saved

    def test_cli_add_event_missing_both_ai_and_manual_fails(self, test_db):
        db_path, exp_id = test_db
        # Missing --type, --date, and --ai
        exit_code = main([
            "add-event",
            "--experiment-id", str(exp_id),
            "--db", str(db_path),
        ])
        assert exit_code == 1

    @patch("birth_time_research.interface.cli.classify_event_text")
    def test_cli_classify_event_standalone(self, mock_classify):
        mock_classify.return_value = AIClassificationResult(
            event_type="Career Change",
            event_date="2023-04-15",
            description="Promoted to Lead Architect",
            confidence=0.94,
            clarification_needed=False,
            model_used="lfm2.5:8b",
        )
        exit_code = main(["classify-event", "Promoted to Lead Architect on 2023-04-15"])
        assert exit_code == 0
