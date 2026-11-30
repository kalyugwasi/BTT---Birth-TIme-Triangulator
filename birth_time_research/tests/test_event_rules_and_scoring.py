"""Tests for life events, astrological rules, and deterministic scoring (Phase 4)."""

import pytest

from birth_time_research.engine.chart_generator import calculate_chart
from birth_time_research.engine.time_search import parse_datetime_with_tz
from birth_time_research.events.event_rules import (
    DEFAULT_RULES,
    get_rules_for_event,
)
from birth_time_research.events.event_schema import EventType, LifeEvent
from birth_time_research.events.event_scoring import (
    CandidateScore,
    score_all_candidates,
    score_candidate_chart,
)


@pytest.fixture
def sample_chart():
    dt = parse_datetime_with_tz("1990-05-15", "14:00:00", "Asia/Kolkata")
    return calculate_chart(1, dt, 28.6139, 77.2090).to_dict()


class TestEventSchema:
    """Test life event creation, validation, and training/validation separation."""

    def test_valid_event_creation(self):
        ev = LifeEvent(
            event_type="Marriage",
            event_date="2015-10-24",
            description="Church wedding ceremony",
            is_training=True,
            weight=1.5,
        )
        assert ev.event_type == "Marriage"
        assert ev.is_training is True
        assert ev.weight == 1.5

    def test_invalid_date_raises_error(self):
        with pytest.raises(ValueError, match="Invalid event_date"):
            LifeEvent(event_type="Marriage", event_date="not-a-date", description="Desc")

    def test_empty_description_raises_error(self):
        with pytest.raises(ValueError, match="description cannot be empty"):
            LifeEvent(event_type="Marriage", event_date="2015-10-24", description="   ")

    def test_negative_weight_raises_error(self):
        with pytest.raises(ValueError, match="weight must be non-negative"):
            LifeEvent(event_type="Marriage", event_date="2015-10-24", description="Desc", weight=-1.0)


class TestAstrologicalRulesAndScoring:
    """Test deterministic evaluation of rules across candidate charts."""

    def test_get_rules_for_event(self):
        marr_rules = get_rules_for_event("Marriage")
        assert len(marr_rules) >= 3

        child_rules = get_rules_for_event("Childbirth")
        assert len(child_rules) >= 3

        career_rules = get_rules_for_event("Career Change")
        assert len(career_rules) >= 2

    def test_score_candidate_chart_deterministic(self, sample_chart):
        events = [
            LifeEvent(event_type="Marriage", event_date="2015-06-20", description="Marriage", weight=1.0),
            LifeEvent(event_type="Childbirth", event_date="2018-02-14", description="First child", weight=1.0),
        ]
        score = score_candidate_chart(sample_chart, events)

        assert isinstance(score, CandidateScore)
        assert score.candidate_id == 1
        assert score.total_score >= 0.0
        assert len(score.event_scores) == 2

        # Attribution check
        for r in score.matched_rules:
            assert r.matched is True
            assert r.score > 0.0
            assert len(r.explanation) > 0

    def test_unevaluated_event_handling(self, sample_chart):
        """Events without registered rules must be transparently reported as unevaluated."""
        events = [
            LifeEvent(event_type="UnregisteredEventType", event_date="2020-01-01", description="Lottery win"),
        ]
        score = score_candidate_chart(sample_chart, events)

        assert score.total_score == 0.0
        assert len(score.unevaluated_events) == 1
        assert "No astrological correlation rules" in score.unevaluated_events[0]["reason"]

    def test_score_all_candidates_ranking(self):
        """Test scoring multiple candidates and sorting descending by score."""
        dt1 = parse_datetime_with_tz("1990-05-15", "14:00:00", "Asia/Kolkata")
        dt2 = parse_datetime_with_tz("1990-05-15", "15:30:00", "Asia/Kolkata")
        chart1 = calculate_chart(1, dt1, 28.6139, 77.2090).to_dict()
        chart2 = calculate_chart(2, dt2, 28.6139, 77.2090).to_dict()

        events = [
            LifeEvent(event_type="Career Change", event_date="2019-04-01", description="New job"),
        ]

        scores = score_all_candidates([chart1, chart2], events)
        assert len(scores) == 2
        # Monotonically non-increasing total score
        assert scores[0].total_score >= scores[1].total_score

    def test_broadened_event_type_aliases(self):
        """Test alias normalization for broadened life event categories."""
        ev_rel = LifeEvent(event_type="relationship", event_date="2022-11-07", description="First relationship")
        assert ev_rel.event_type == EventType.RELATIONSHIP.value

        ev_asset = LifeEvent(event_type="laptop", event_date="2023-10-17", description="MacBook purchase")
        assert ev_asset.event_type == EventType.PROPERTY_ASSET.value

        ev_exam = LifeEvent(event_type="interview", event_date="2024-05-10", description="Tech interview")
        assert ev_exam.event_type == EventType.COMPETITION_EXAM.value

    def test_broadened_categories_have_rules(self):
        """Verify that newly added categories have active astrological rules."""
        for cat in [
            EventType.RELATIONSHIP.value,
            EventType.PROPERTY_ASSET.value,
            EventType.COMPETITION_EXAM.value,
            EventType.ACHIEVEMENT.value,
            EventType.SPIRITUAL.value,
        ]:
            rules = get_rules_for_event(cat)
            assert len(rules) >= 2, f"Expected at least 2 rules for {cat}, got {len(rules)}"
