"""Astrological chart generator integrating PyJHora and Swiss Ephemeris.

Provides calculation of Rasi (D1), Navamsa (D9), Dasamsa (D10),
planetary longitudes, nakshatras, and retrograde status for candidate timestamps.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
import swisseph as swe

# Import PyJHora submodules
from jhora.panchanga import drik
from jhora import utils, const
from jhora.horoscope.chart import charts, house

# Ensure Lahiri Ayanamsa is configured
swe.set_sid_mode(swe.SIDM_LAHIRI)

PLANET_NAMES = {
    const.SUN_ID: "Sun",
    const.MOON_ID: "Moon",
    const.MARS_ID: "Mars",
    const.MERCURY_ID: "Mercury",
    const.JUPITER_ID: "Jupiter",
    const.VENUS_ID: "Venus",
    const.SATURN_ID: "Saturn",
    const.RAHU_ID: "Rahu",
    const.KETU_ID: "Ketu",
}

SIGN_NAMES = [
    "Aries", "Taurus", "Gemini", "Cancer",
    "Leo", "Virgo", "Libra", "Scorpio",
    "Sagittarius", "Capricorn", "Aquarius", "Pisces"
]


@dataclass
class PlanetPosition:
    """Astrological position for a single planet or ascendant."""
    id: str | int
    name: str
    sign: int  # 0 to 11 (0=Aries, 11=Pisces)
    sign_name: str
    degree_in_sign: float  # 0.0 to 30.0
    absolute_longitude: float  # 0.0 to 360.0
    nakshatra: int  # 1 to 27
    pada: int  # 1 to 4
    is_retrograde: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CandidateChart:
    """Complete astrological chart data for a single candidate timestamp."""
    candidate_id: int
    local_timestamp: str  # Local ISO-8601
    utc_timestamp: str    # UTC ISO-8601
    birth_time_local: str # HH:MM:SS.ffffff
    julian_day: float
    latitude: float
    longitude: float
    timezone_name: str
    timezone_offset: float
    ayanamsa: str
    calculation_settings: Dict[str, Any]
    lagna: PlanetPosition
    planets: Dict[str, PlanetPosition]
    divisional_charts: Dict[str, Dict[str, Tuple[int, float]]]  # D1, D9, D60, D10

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "local_timestamp": self.local_timestamp,
            "utc_timestamp": self.utc_timestamp,
            "birth_time_local": self.birth_time_local,
            "julian_day": self.julian_day,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "timezone_name": self.timezone_name,
            "timezone_offset": self.timezone_offset,
            "ayanamsa": self.ayanamsa,
            "calculation_settings": self.calculation_settings,
            "lagna": self.lagna.to_dict(),
            "planets": {k: v.to_dict() for k, v in self.planets.items()},
            "divisional_charts": self.divisional_charts,
        }


def _ensure_sid_mode() -> None:
    """Maintain Lahiri Ayanamsa in Swiss Ephemeris."""
    swe.set_sid_mode(swe.SIDM_LAHIRI)


def datetime_to_jd_and_place(
    dt: datetime,
    latitude: float,
    longitude: float,
    timezone_offset: Optional[float] = None,
) -> Tuple[float, Any]:
    """Convert a timezone-aware datetime and coordinates into Julian Day and Place.

    Args:
        dt: Timezone-aware datetime.
        latitude: Geographic latitude in degrees.
        longitude: Geographic longitude in degrees.
        timezone_offset: Optional UTC offset in hours. If omitted, extracted from dt.

    Returns:
        Tuple of (julian_day, drik.Place).
    """
    if dt.tzinfo is None:
        raise ValueError("Datetime must be timezone-aware.")

    if timezone_offset is None:
        tz_delta = dt.utcoffset()
        if tz_delta is None:
            raise ValueError("Unable to determine UTC offset from datetime.")
        timezone_offset = tz_delta.total_seconds() / 3600.0

    dob_tuple = (dt.year, dt.month, dt.day)
    # Total fractional seconds
    sec_float = dt.second + (dt.microsecond / 1_000_000.0)
    tob_tuple = (dt.hour, dt.minute, sec_float)

    jd = utils.julian_day_number(dob_tuple, tob_tuple)
    place = drik.Place(
        name="Location",
        latitude=float(latitude),
        longitude=float(longitude),
        timezone=float(timezone_offset),
    )
    return jd, place


def calculate_chart(
    candidate_id: int,
    dt: datetime,
    latitude: float,
    longitude: float,
    timezone_offset: Optional[float] = None,
    ayanamsa: str = "Lahiri",
    calculation_settings: Optional[Dict[str, Any]] = None,
) -> CandidateChart:
    """Calculate astrological chart for a single timestamp using PyJHora.

    Args:
        candidate_id: Identifier index (e.g. 1..120).
        dt: Timezone-aware datetime (local time).
        latitude: Latitude in degrees [-90, 90].
        longitude: Longitude in degrees [-180, 180].
        timezone_offset: Optional timezone offset in hours.
        ayanamsa: Ayanamsa model name (default: 'Lahiri').
        calculation_settings: Optional dictionary of calculation parameters.

    Returns:
        CandidateChart containing D1, D9, D60, D10, Lagna, and planetary positions.
    """
    _ensure_sid_mode()
    jd, place = datetime_to_jd_and_place(dt, latitude, longitude, timezone_offset)
    actual_tz = place.timezone

    utc_dt = dt.astimezone(timezone.utc)
    settings = calculation_settings or {
        "ayanamsa": ayanamsa,
        "ephemeris": "Swiss Ephemeris",
        "house_system": "Whole Sign",
        "chart_engine": "PyJHora Drik",
    }

    # Calculate D1 (Rasi) Chart
    rasi_data = charts.rasi_chart(jd, place)

    # Calculate D9 (Navamsa), D60 (Shashtyamsa), and D10 (Dasamsa)
    navamsa_data = charts.navamsa_chart(rasi_data)
    shashtyamsa_data = charts.shashtyamsa_chart(rasi_data)
    dasamsa_data = charts.dasamsa_chart(rasi_data)

    # Detect retrograde planets
    retrograde_planets = set()
    try:
        retro_info = charts.planets_in_retrograde(jd, place)
        if retro_info and isinstance(retro_info, list):
            retrograde_planets = set(retro_info)
    except Exception:
        retrograde_planets = set()

    # Parse Lagna position
    lagna_raw = rasi_data[0]  # ['L', (sign, degree)]
    lagna_sign = int(lagna_raw[1][0])
    lagna_deg = float(lagna_raw[1][1])
    lagna_abs = (lagna_sign * 30.0) + lagna_deg
    nak_no, pada_no, _ = drik.nakshatra_pada(lagna_abs)

    lagna_pos = PlanetPosition(
        id="L",
        name="Lagna",
        sign=lagna_sign,
        sign_name=SIGN_NAMES[lagna_sign],
        degree_in_sign=lagna_deg,
        absolute_longitude=lagna_abs,
        nakshatra=int(nak_no),
        pada=int(pada_no),
        is_retrograde=False,
    )

    # Parse planets (Sun=0 .. Ketu=8)
    planets: Dict[str, PlanetPosition] = {}
    for item in rasi_data[1:]:
        p_id = item[0]
        if p_id not in PLANET_NAMES:
            continue
        p_name = PLANET_NAMES[p_id]
        sign = int(item[1][0])
        deg = float(item[1][1])
        abs_long = (sign * 30.0) + deg
        p_nak, p_pada, _ = drik.nakshatra_pada(abs_long)
        is_retro = (p_id in retrograde_planets)

        planets[p_name] = PlanetPosition(
            id=p_id,
            name=p_name,
            sign=sign,
            sign_name=SIGN_NAMES[sign],
            degree_in_sign=deg,
            absolute_longitude=abs_long,
            nakshatra=int(p_nak),
            pada=int(p_pada),
            is_retrograde=is_retro,
        )

    # Format divisional chart mappings (D1, D9, D60, D10)
    divisional_charts: Dict[str, Dict[str, Tuple[int, float]]] = {
        "D1": {},
        "D9": {},
        "D60": {},
        "D10": {},
    }

    # Populate D1
    divisional_charts["D1"]["Lagna"] = (lagna_sign, lagna_deg)
    for p_name, p_pos in planets.items():
        divisional_charts["D1"][p_name] = (p_pos.sign, p_pos.degree_in_sign)

    # Populate D9
    for item in navamsa_data:
        p_key = "Lagna" if item[0] == "L" else PLANET_NAMES.get(item[0])
        if p_key:
            divisional_charts["D9"][p_key] = (int(item[1][0]), float(item[1][1]))

    # Populate D60
    for item in shashtyamsa_data:
        p_key = "Lagna" if item[0] == "L" else PLANET_NAMES.get(item[0])
        if p_key:
            divisional_charts["D60"][p_key] = (int(item[1][0]), float(item[1][1]))

    # Populate D10
    for item in dasamsa_data:
        p_key = "Lagna" if item[0] == "L" else PLANET_NAMES.get(item[0])
        if p_key:
            divisional_charts["D10"][p_key] = (int(item[1][0]), float(item[1][1]))

    tz_name = str(dt.tzinfo) if dt.tzinfo else "UTC"

    return CandidateChart(
        candidate_id=candidate_id,
        local_timestamp=dt.isoformat(),
        utc_timestamp=utc_dt.isoformat(),
        birth_time_local=dt.strftime("%H:%M:%S.%f"),
        julian_day=jd,
        latitude=float(latitude),
        longitude=float(longitude),
        timezone_name=tz_name,
        timezone_offset=actual_tz,
        ayanamsa=ayanamsa,
        calculation_settings=settings,
        lagna=lagna_pos,
        planets=planets,
        divisional_charts=divisional_charts,
    )


def generate_candidate_charts(
    candidate_timestamps: List[datetime],
    latitude: float,
    longitude: float,
    timezone_offset: Optional[float] = None,
    ayanamsa: str = "Lahiri",
    calculation_settings: Optional[Dict[str, Any]] = None,
) -> List[CandidateChart]:
    """Generate charts for all provided candidate timestamps (e.g. 120 timestamps).

    Args:
        candidate_timestamps: List of timezone-aware datetimes.
        latitude: Geographic latitude in degrees.
        longitude: Geographic longitude in degrees.
        timezone_offset: Optional UTC offset in hours.
        ayanamsa: Ayanamsa model name.
        calculation_settings: Optional dictionary of calculation parameters.

    Returns:
        List of CandidateChart instances matching each timestamp.
    """
    charts_list: List[CandidateChart] = []
    for idx, dt in enumerate(candidate_timestamps, start=1):
        chart = calculate_chart(
            candidate_id=idx,
            dt=dt,
            latitude=latitude,
            longitude=longitude,
            timezone_offset=timezone_offset,
            ayanamsa=ayanamsa,
            calculation_settings=calculation_settings,
        )
        charts_list.append(chart)
    return charts_list
