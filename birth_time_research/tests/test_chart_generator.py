"""Tests for chart generation and feature extraction using PyJHora."""

from datetime import datetime
import pytest

from birth_time_research.engine.chart_generator import (
    calculate_chart,
    datetime_to_jd_and_place,
    generate_candidate_charts,
    SIGN_NAMES,
)
from birth_time_research.engine.chart_features import (
    extract_chart_features,
    get_conjunctions,
    get_house_lords,
    get_house_of_sign,
    get_planetary_aspects,
    get_planets_in_houses,
    get_sign_of_house,
)
from birth_time_research.engine.time_search import (
    generate_candidate_times,
    parse_datetime_with_tz,
)


@pytest.fixture
def sample_datetime() -> datetime:
    return parse_datetime_with_tz("1990-05-15", "14:00:00", "Asia/Kolkata")


class TestChartCalculation:
    """Test PyJHora integration and astrological chart calculations."""

    def test_datetime_to_jd_and_place(self, sample_datetime):
        jd, place = datetime_to_jd_and_place(sample_datetime, 28.6139, 77.2090)
        assert jd > 2400000.0
        assert place.latitude == 28.6139
        assert place.longitude == 77.2090
        assert place.timezone == 5.5

    def test_calculate_single_chart(self, sample_datetime):
        chart = calculate_chart(
            candidate_id=1,
            dt=sample_datetime,
            latitude=28.6139,
            longitude=77.2090,
        )
        assert chart.candidate_id == 1
        assert chart.lagna.name == "Lagna"
        assert 0 <= chart.lagna.sign <= 11
        assert 0.0 <= chart.lagna.degree_in_sign < 30.0
        assert 0.0 <= chart.lagna.absolute_longitude < 360.0
        assert 1 <= chart.lagna.nakshatra <= 27
        assert 1 <= chart.lagna.pada <= 4

        # 9 Classical Vedic Grahas
        expected_planets = {"Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Rahu", "Ketu"}
        assert set(chart.planets.keys()) == expected_planets

        for p_name, p_pos in chart.planets.items():
            assert 0 <= p_pos.sign <= 11
            assert 0.0 <= p_pos.degree_in_sign < 30.0
            assert 1 <= p_pos.nakshatra <= 27
            assert 1 <= p_pos.pada <= 4
            assert isinstance(p_pos.is_retrograde, bool)

        # Divisional charts (D1, D9, D60, D10)
        assert "D1" in chart.divisional_charts
        assert "D9" in chart.divisional_charts
        assert "D60" in chart.divisional_charts
        assert "D10" in chart.divisional_charts
        assert "Lagna" in chart.divisional_charts["D9"]
        assert "Sun" in chart.divisional_charts["D9"]
        assert "Lagna" in chart.divisional_charts["D60"]
        assert "Lagna" in chart.divisional_charts["D10"]

    def test_generate_120_candidate_charts(self):
        """Phase 2 core requirement: calculate exactly 120 candidate charts."""
        start_dt = parse_datetime_with_tz("1990-05-15", "14:00:00", "Asia/Kolkata")
        end_dt = parse_datetime_with_tz("1990-05-15", "16:00:00", "Asia/Kolkata")
        timestamps = generate_candidate_times(start_dt, end_dt, num_candidates=120)

        charts = generate_candidate_charts(
            candidate_timestamps=timestamps,
            latitude=28.6139,
            longitude=77.2090,
        )

        assert len(charts) == 120
        assert charts[0].candidate_id == 1
        assert charts[-1].candidate_id == 120

        # Endpoint verification
        assert charts[0].local_timestamp == start_dt.isoformat()
        assert charts[-1].local_timestamp == end_dt.isoformat()
        assert charts[0].utc_timestamp.endswith("+00:00")

        # Lagna advances as time moves forward over 2 hours
        first_lagna_abs = charts[0].lagna.absolute_longitude
        last_lagna_abs = charts[-1].lagna.absolute_longitude
        # In 2 hours, Earth rotates ~30 degrees (1 zodiac sign)
        lagna_diff = (last_lagna_abs - first_lagna_abs) % 360.0
        assert 20.0 < lagna_diff < 40.0


class TestChartFeatures:
    """Test astrological feature extraction, house positions, lords, and aspects."""

    def test_house_and_sign_calculations(self):
        # If Lagna is Leo (4), Leo is 1st house
        assert get_house_of_sign(4, 4) == 1
        # Virgo (5) is 2nd house
        assert get_house_of_sign(4, 5) == 2
        # Cancer (3) is 12th house
        assert get_house_of_sign(4, 3) == 12
        # Aries (0) is 9th house from Leo (4)
        assert get_house_of_sign(4, 0) == 9

        # Inverse mapping: sign of house
        assert get_sign_of_house(4, 1) == 4
        assert get_sign_of_house(4, 9) == 0
        assert get_sign_of_house(4, 12) == 3

    def test_house_lords(self):
        # Aries Lagna (0)
        lords_aries = get_house_lords(0)
        assert lords_aries[1] == "Mars"     # Aries
        assert lords_aries[2] == "Venus"    # Taurus
        assert lords_aries[9] == "Jupiter"  # Sagittarius
        assert lords_aries[10] == "Saturn"  # Capricorn

        # Leo Lagna (4)
        lords_leo = get_house_lords(4)
        assert lords_leo[1] == "Sun"        # Leo
        assert lords_leo[4] == "Mars"       # Scorpio
        assert lords_leo[9] == "Mars"       # Aries
        assert lords_leo[10] == "Venus"     # Taurus

    def test_planets_in_houses_and_conjunctions(self, sample_datetime):
        chart = calculate_chart(1, sample_datetime, 28.6139, 77.2090)
        d1_houses = get_planets_in_houses(chart, "D1")

        # Total planets across all 12 houses must equal 9
        total_p = sum(len(planets) for planets in d1_houses.values())
        assert total_p == 9

        conjunctions = get_conjunctions(chart, "D1")
        assert isinstance(conjunctions, dict)

    def test_special_aspects(self, sample_datetime):
        chart = calculate_chart(1, sample_datetime, 28.6139, 77.2090)
        aspects = get_planetary_aspects(chart, "D1")

        # Mars has 3 aspects (4th, 7th, 8th from its position)
        assert len(aspects["Mars"]) == 3
        # Jupiter has 3 aspects (5th, 7th, 9th from its position)
        assert len(aspects["Jupiter"]) == 3
        # Saturn has 3 aspects (3rd, 7th, 10th from its position)
        assert len(aspects["Saturn"]) == 3
        # Sun has 1 aspect (7th from its position)
        assert len(aspects["Sun"]) == 1

    def test_extract_chart_features(self, sample_datetime):
        chart = calculate_chart(1, sample_datetime, 28.6139, 77.2090)
        features = extract_chart_features(chart)

        assert features["candidate_id"] == 1
        assert "lagna_sign" in features
        assert "house_lords" in features
        assert "d1_houses" in features
        assert "d9_houses" in features
        assert "d10_houses" in features
        assert "d1_aspects" in features
        assert "planet_placements" in features
        assert "Mars" in features["planet_placements"]
        assert "D1" in features["planet_placements"]["Mars"]
        assert "D9" in features["planet_placements"]["Mars"]
