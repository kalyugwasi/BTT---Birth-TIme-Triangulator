"""Tests for engine.time_search candidate generation and validation."""

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import pytest

from birth_time_research.engine.time_search import (
    candidates_to_iso,
    generate_candidate_times,
    parse_datetime_with_tz,
    parse_timezone,
    validate_coordinates,
    validate_interval,
)


class TestTimezoneAndParsing:
    """Test birth-time input validation and timezone parsing/conversion."""

    def test_parse_timezone_iana(self):
        tz_kolkata = parse_timezone("Asia/Kolkata")
        assert isinstance(tz_kolkata, ZoneInfo)
        assert tz_kolkata.key == "Asia/Kolkata"

        tz_utc = parse_timezone("UTC")
        assert isinstance(tz_utc, (ZoneInfo, timezone))

    def test_parse_timezone_offset(self):
        tz_plus = parse_timezone("+05:30")
        assert tz_plus == timezone(timedelta(hours=5, minutes=30))

        tz_minus = parse_timezone("-04:00")
        assert tz_minus == timezone(timedelta(hours=-4))

        tz_z = parse_timezone("Z")
        assert tz_z == timezone.utc

    def test_parse_timezone_invalid(self):
        with pytest.raises(ValueError, match="Unknown timezone"):
            parse_timezone("Invalid/Nowhere_City")

        with pytest.raises(ValueError, match="Invalid offset"):
            parse_timezone("+25:00")

        with pytest.raises(ValueError, match="cannot be empty"):
            parse_timezone("   ")

    def test_parse_datetime_with_tz_valid(self):
        dt = parse_datetime_with_tz("1995-10-24", "14:30:00", "Asia/Kolkata")
        assert dt.year == 1995
        assert dt.month == 10
        assert dt.day == 24
        assert dt.hour == 14
        assert dt.minute == 30
        assert dt.second == 0
        assert dt.tzinfo is not None

        # Format with HH:MM (without seconds)
        dt2 = parse_datetime_with_tz("1995-10-24", "14:30", "+05:30")
        assert dt2.hour == 14
        assert dt2.minute == 30
        assert dt2.second == 0

    def test_timezone_conversion(self):
        """Verify timezone conversion preserves absolute UTC instant."""
        dt_local = parse_datetime_with_tz("2000-01-01", "12:00:00", "+05:30")
        dt_utc = dt_local.astimezone(timezone.utc)
        assert dt_utc.hour == 6
        assert dt_utc.minute == 30
        assert dt_local.timestamp() == dt_utc.timestamp()

    def test_invalid_date_formats(self):
        with pytest.raises(ValueError, match="Invalid date format"):
            parse_datetime_with_tz("24-10-1995", "14:30", "UTC")

        with pytest.raises(ValueError, match="Invalid date format"):
            parse_datetime_with_tz("1995-02-31", "14:30", "UTC")

    def test_invalid_time_formats(self):
        with pytest.raises(ValueError, match="Invalid time format"):
            parse_datetime_with_tz("1995-10-24", "25:00", "UTC")

        with pytest.raises(ValueError, match="Invalid time format"):
            parse_datetime_with_tz("1995-10-24", "not-a-time", "UTC")


class TestIntervalAndCoordinates:
    """Test interval validation and endpoint checks."""

    def test_valid_interval(self):
        start = parse_datetime_with_tz("1990-01-01", "10:00", "UTC")
        end = parse_datetime_with_tz("1990-01-01", "12:00", "UTC")
        validate_interval(start, end)  # should not raise

    def test_endpoint_handling_start_equal_end(self):
        """Interval with start == end must be rejected."""
        start = parse_datetime_with_tz("1990-01-01", "10:00", "UTC")
        end = parse_datetime_with_tz("1990-01-01", "10:00", "UTC")
        with pytest.raises(ValueError, match="must be strictly before"):
            validate_interval(start, end)

    def test_endpoint_handling_start_after_end(self):
        """Interval with start > end must be rejected."""
        start = parse_datetime_with_tz("1990-01-01", "12:00", "UTC")
        end = parse_datetime_with_tz("1990-01-01", "10:00", "UTC")
        with pytest.raises(ValueError, match="must be strictly before"):
            validate_interval(start, end)

    def test_naive_datetime_rejected(self):
        naive_start = datetime(1990, 1, 1, 10, 0)
        aware_end = datetime(1990, 1, 1, 12, 0, tzinfo=timezone.utc)
        with pytest.raises(ValueError, match="must be timezone-aware"):
            validate_interval(naive_start, aware_end)

    def test_coordinate_validation(self):
        lat, lon = validate_coordinates(28.6139, 77.2090)
        assert lat == 28.6139
        assert lon == 77.2090

        with pytest.raises(ValueError, match="Latitude"):
            validate_coordinates(95.0, 0.0)

        with pytest.raises(ValueError, match="Longitude"):
            validate_coordinates(0.0, 190.0)


class TestCandidateGeneration:
    """Test candidate timestamp generation, uniqueness, count, and endpoint handling."""

    def test_exactly_120_unique_candidates(self):
        """Core requirement: generate exactly 120 unique candidate timestamps."""
        start = parse_datetime_with_tz("1985-06-15", "06:00:00", "Asia/Kolkata")
        end = parse_datetime_with_tz("1985-06-15", "08:00:00", "Asia/Kolkata")

        candidates = generate_candidate_times(start, end, num_candidates=120, endpoint=True)

        assert len(candidates) == 120
        # Strict uniqueness verification
        assert len(set(candidates)) == 120

    def test_candidate_endpoint_accuracy(self):
        """Verify first candidate is start_dt and last candidate is end_dt."""
        start = parse_datetime_with_tz("1985-06-15", "06:00:00", "Asia/Kolkata")
        end = parse_datetime_with_tz("1985-06-15", "08:00:00", "Asia/Kolkata")

        candidates = generate_candidate_times(start, end, num_candidates=120, endpoint=True)

        assert candidates[0] == start
        assert candidates[-1] == end

    def test_candidate_monotonic_ordering_and_spacing(self):
        """Verify candidates are strictly increasing and evenly spaced."""
        start = parse_datetime_with_tz("1985-06-15", "06:00:00", "UTC")
        end = parse_datetime_with_tz("1985-06-15", "08:00:00", "UTC")

        candidates = generate_candidate_times(start, end, num_candidates=120, endpoint=True)

        expected_step = (end - start) / 119
        for i in range(len(candidates) - 1):
            assert candidates[i] < candidates[i + 1]
            diff = candidates[i + 1] - candidates[i]
            # Floating-point delta within 1 millisecond tolerance
            assert abs((diff - expected_step).total_seconds()) < 0.001

    def test_candidate_generation_independent_of_astrology(self):
        """Candidate generation functions purely on time mathematics, isolated from astrology engines."""
        start = parse_datetime_with_tz("2020-03-01", "00:00:00", "UTC")
        end = parse_datetime_with_tz("2020-03-01", "02:00:00", "UTC")

        candidates = generate_candidate_times(start, end, num_candidates=120)
        assert len(candidates) == 120

        # Step for 2 hours (7200 seconds) over 119 intervals = ~60.5042 seconds
        step_seconds = (candidates[1] - candidates[0]).total_seconds()
        assert round(step_seconds, 4) == round(7200 / 119, 4)

    def test_single_candidate_generation(self):
        start = parse_datetime_with_tz("2020-03-01", "00:00:00", "UTC")
        end = parse_datetime_with_tz("2020-03-01", "02:00:00", "UTC")
        candidates = generate_candidate_times(start, end, num_candidates=1)
        assert candidates == [start]

    def test_candidates_to_iso(self):
        start = parse_datetime_with_tz("2020-03-01", "00:00:00", "UTC")
        end = parse_datetime_with_tz("2020-03-01", "01:00:00", "UTC")
        candidates = generate_candidate_times(start, end, num_candidates=5)
        iso_list = candidates_to_iso(candidates)
        assert len(iso_list) == 5
        assert iso_list[0] == "2020-03-01T00:00:00+00:00"
        assert iso_list[-1] == "2020-03-01T01:00:00+00:00"
