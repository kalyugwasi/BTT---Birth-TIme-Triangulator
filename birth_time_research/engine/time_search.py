"""Time search and candidate timestamp generation module.

Handles birth-time validation, timezone localization/conversion,
and deterministic candidate generation across time intervals.
"""

from __future__ import annotations

from datetime import datetime, time, timedelta, timezone
import re
from typing import List, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def parse_timezone(tz_identifier: str) -> timezone | ZoneInfo:
    """Parse and return a timezone object from an IANA name or UTC offset string.

    Supports:
        - IANA names: e.g. 'Asia/Kolkata', 'UTC', 'America/New_York'
        - Offset strings: e.g. '+05:30', '-08:00', '+00:00', 'Z'

    Args:
        tz_identifier: String representing the timezone name or offset.

    Returns:
        timezone or ZoneInfo instance.

    Raises:
        ValueError: If tz_identifier cannot be resolved to a valid timezone.
    """
    clean_tz = tz_identifier.strip()
    if not clean_tz:
        raise ValueError("Timezone identifier cannot be empty.")

    # Match Z or z for UTC
    if clean_tz.upper() == "Z":
        return timezone.utc

    # Match UTC offset format (+HH:MM or -HH:MM or +HHMM / -HHMM)
    offset_match = re.match(r"^([+-])(\d{2}):?(\d{2})$", clean_tz)
    if offset_match:
        sign, hours, minutes = offset_match.groups()
        h = int(hours)
        m = int(minutes)
        if h > 23 or m > 59:
            raise ValueError(f"Invalid offset hours/minutes in timezone: {clean_tz}")
        delta = timedelta(hours=h, minutes=m)
        if sign == "-":
            delta = -delta
        return timezone(delta)

    # Attempt IANA ZoneInfo lookup
    try:
        return ZoneInfo(clean_tz)
    except ZoneInfoNotFoundError:
        raise ValueError(
            f"Unknown timezone '{clean_tz}'. Please provide a valid IANA name (e.g. 'Asia/Kolkata') "
            f"or offset (e.g. '+05:30')."
        )


def parse_datetime_with_tz(
    date_str: str,
    time_str: str,
    tz_identifier: str,
) -> datetime:
    """Parse date, time, and timezone strings into a timezone-aware datetime.

    Args:
        date_str: Date string in 'YYYY-MM-DD' format.
        time_str: Time string in 'HH:MM' or 'HH:MM:SS' format (24-hour).
        tz_identifier: IANA timezone name or UTC offset string.

    Returns:
        Timezone-aware datetime instance.

    Raises:
        ValueError: On malformed input format or invalid date/time/timezone values.
    """
    date_str = date_str.strip()
    time_str = time_str.strip()

    # Parse date
    try:
        parsed_date = datetime.strptime(date_str, "%Y-%m-%d").date()
    except ValueError as exc:
        raise ValueError(f"Invalid date format '{date_str}'. Expected 'YYYY-MM-DD'.") from exc

    # Parse time (allow HH:MM or HH:MM:SS)
    parsed_time: time
    for fmt in ("%H:%M:%S", "%H:%M"):
        try:
            parsed_time = datetime.strptime(time_str, fmt).time()
            break
        except ValueError:
            continue
    else:
        raise ValueError(f"Invalid time format '{time_str}'. Expected 'HH:MM' or 'HH:MM:SS'.")

    tz = parse_timezone(tz_identifier)
    dt_naive = datetime.combine(parsed_date, parsed_time)
    return dt_naive.replace(tzinfo=tz)


def validate_interval(start_dt: datetime, end_dt: datetime) -> None:
    """Validate that start and end datetimes form a valid, positive interval.

    Args:
        start_dt: Start datetime (timezone-aware).
        end_dt: End datetime (timezone-aware).

    Raises:
        ValueError: If datetimes are naive, have incomparable timezones,
                    or start_dt >= end_dt.
    """
    if start_dt.tzinfo is None or end_dt.tzinfo is None:
        raise ValueError("Both start_dt and end_dt must be timezone-aware.")

    if start_dt >= end_dt:
        raise ValueError(
            f"Start datetime ({start_dt.isoformat()}) must be strictly before "
            f"end datetime ({end_dt.isoformat()}). Interval cannot be zero or negative."
        )


def validate_coordinates(latitude: float, longitude: float) -> Tuple[float, float]:
    """Validate geographic coordinates.

    Args:
        latitude: Latitude in degrees [-90.0, 90.0].
        longitude: Longitude in degrees [-180.0, 180.0].

    Returns:
        Validated (latitude, longitude) tuple.

    Raises:
        ValueError: If latitude or longitude is outside valid bounds.
    """
    if not (-90.0 <= latitude <= 90.0):
        raise ValueError(f"Latitude {latitude} must be between -90.0 and 90.0 degrees.")
    if not (-180.0 <= longitude <= 180.0):
        raise ValueError(f"Longitude {longitude} must be between -180.0 and 180.0 degrees.")
    return (float(latitude), float(longitude))


def generate_candidate_times(
    start_dt: datetime,
    end_dt: datetime,
    num_candidates: int = 120,
    endpoint: bool = True,
) -> List[datetime]:
    """Generate evenly spaced candidate timestamps across [start_dt, end_dt].

    Ensures deterministic candidate generation:
    - Generates exactly `num_candidates` timestamps.
    - If `endpoint` is True, first candidate is `start_dt` and last candidate is `end_dt`.
    - Every candidate is strictly unique and ordered monotonically.

    Args:
        start_dt: Start of search interval (timezone-aware).
        end_dt: End of search interval (timezone-aware).
        num_candidates: Number of candidate timestamps to generate (default: 120).
        endpoint: If True, include end_dt as the final candidate.

    Returns:
        List of exactly `num_candidates` timezone-aware datetime instances.

    Raises:
        ValueError: If num_candidates < 1, start_dt >= end_dt, or if the duration
                    is too narrow to guarantee unique timestamps.
    """
    if num_candidates < 1:
        raise ValueError(f"num_candidates must be at least 1, got {num_candidates}.")

    validate_interval(start_dt, end_dt)

    if num_candidates == 1:
        return [start_dt]

    total_delta = end_dt - start_dt
    divisor = (num_candidates - 1) if endpoint else num_candidates
    step = total_delta / divisor

    # Verify duration is sufficient to produce unique timestamps with microsecond resolution
    total_microseconds = int(total_delta.total_seconds() * 1_000_000)
    if total_microseconds < divisor:
        raise ValueError(
            f"Interval {total_delta} is too small to generate {num_candidates} unique timestamps."
        )

    candidates: List[datetime] = []
    for i in range(num_candidates):
        if endpoint and i == num_candidates - 1:
            cand = end_dt
        else:
            cand = start_dt + (step * i)
        candidates.append(cand)

    # Enforce strictly exactly num_candidates
    if len(candidates) != num_candidates:
        raise RuntimeError(
            f"Candidate generator error: expected {num_candidates} timestamps, generated {len(candidates)}."
        )

    # Enforce uniqueness
    if len(set(candidates)) != num_candidates:
        raise ValueError(
            f"Generated candidates contain duplicates due to precision truncation in interval {total_delta}."
        )

    return candidates


def candidates_to_iso(candidates: List[datetime]) -> List[str]:
    """Convert a list of candidate datetimes to ISO 8601 strings."""
    return [c.isoformat() for c in candidates]
