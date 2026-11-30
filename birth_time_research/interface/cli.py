"""Command-line interface for the Birth Time Research & Rectification Engine.

Supports:
- Generating candidate times and Kundalis (Phase 1 & 2)
- Database persistence in SQLite and CSV/JSON export (Phase 3)
- Life-event recording and deterministic scoring (Phase 4)
- Candidate ranking and interval refinement (Phase 5)
- Research validation and baseline testing (Phase 6)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

from birth_time_research.data.db import (
    DEFAULT_DB_PATH,
    create_experiment,
    delete_event,
    delete_experiment,
    export_experiment_csv,
    export_experiment_json,
    get_candidate_charts,
    get_candidate_scores,
    get_event_by_id,
    get_events,
    get_experiment,
    init_db,
    list_experiments,
    save_candidate_charts,
    save_candidate_scores,
    save_event,
    update_event,
)
from birth_time_research.engine.chart_generator import generate_candidate_charts
from birth_time_research.engine.time_search import (
    candidates_to_iso,
    generate_candidate_times,
    parse_datetime_with_tz,
    validate_coordinates,
)
from birth_time_research.events.event_schema import EventType, LifeEvent
from birth_time_research.events.event_scoring import CandidateScore, score_all_candidates
from birth_time_research.events.ai_classifier import (
    AIClassificationResult,
    OllamaServiceError,
    classify_event_text,
)
from birth_time_research.experiments.refinement import (
    CandidateRegion,
    create_refined_experiment,
    identify_high_scoring_regions,
)
from birth_time_research.experiments.reports import format_research_report, save_research_report
from birth_time_research.experiments.validation import validate_experiment


def create_parser() -> argparse.ArgumentParser:
    """Create and configure the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="birth-time-research",
        description="Birth Time Research & Rectification Engine (Phases 1 - 6)",
    )
    parser.add_argument("--db", type=str, default=None, help="Custom SQLite database file path")

    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # Command: generate
    gen_parser = subparsers.add_parser(
        "generate",
        help="Generate candidate timestamps and charts across a specified interval",
    )
    gen_parser.add_argument("--subject-id", type=str, default="Anonymous-001", help="Subject identifier / pseudonym")
    gen_parser.add_argument("--birthplace", type=str, default=None, help="Birthplace city or description")
    gen_parser.add_argument("--date", required=True, help="Birth date in YYYY-MM-DD format (e.g. 1990-05-15)")
    gen_parser.add_argument("--start-time", required=True, help="Earliest birth time in HH:MM[:SS] format")
    gen_parser.add_argument("--end-time", required=True, help="Latest birth time in HH:MM[:SS] format")
    gen_parser.add_argument("--timezone", required=True, help="Timezone as IANA name or UTC offset")
    gen_parser.add_argument("--lat", type=float, default=None, help="Geographic latitude in degrees [-90, 90]")
    gen_parser.add_argument("--lon", type=float, default=None, help="Geographic longitude in degrees [-180, 180]")
    gen_parser.add_argument("--count", type=int, default=120, help="Number of candidate timestamps (default: 120)")
    gen_parser.add_argument("--endpoint-policy", choices=["inclusive", "exclusive"], default="inclusive", help="Endpoint inclusion policy")
    gen_parser.add_argument("--calculate-charts", action="store_true", help="Calculate D1, D9, D60, D10 charts")
    gen_parser.add_argument("--save-db", action="store_true", help="Save experiment and charts to SQLite database")
    gen_parser.add_argument("--output", type=str, default=None, help="Save candidate data as JSON")
    gen_parser.add_argument("--show-all", action="store_true", help="Print all candidate timestamps")

    # Command: interactive
    subparsers.add_parser("interactive", help="Start an interactive session asking for birth details step-by-step")

    # Command: list-experiments
    subparsers.add_parser("list-experiments", help="List all experiments in the database")

    # Command: delete-experiment
    del_exp_parser = subparsers.add_parser("delete-experiment", help="Delete an experiment and its associated charts/scores")
    del_exp_parser.add_argument("--db", type=str, default=argparse.SUPPRESS, help="Database file path")
    del_exp_parser.add_argument("--experiment-id", type=int, required=True, help="Target experiment ID to delete")
    del_exp_parser.add_argument("--yes", action="store_true", help="Bypass deletion confirmation prompt")

    # Command: add-event
    ev_parser = subparsers.add_parser("add-event", help="Record a documented life event for an experiment")
    ev_parser.add_argument("--db", type=str, default=argparse.SUPPRESS, help="Database file path")
    ev_parser.add_argument("--experiment-id", type=int, required=True, help="Target experiment ID")
    ev_parser.add_argument(
        "--type",
        required=False,
        choices=[e.value for e in EventType],
        help="Life event type (required if not using --ai)",
    )
    ev_parser.add_argument("--date", required=False, help="Event date in YYYY-MM-DD format (required if not using --ai)")
    ev_parser.add_argument("--desc", required=False, help="Brief event description (required if not using --ai)")
    ev_parser.add_argument("--time", type=str, default=None, help="Optional event time in HH:MM[:SS]")
    ev_parser.add_argument("--validation", action="store_true", help="Mark as held-out validation event (default: training)")
    ev_parser.add_argument("--weight", type=float, default=1.0, help="Relative weight (default: 1.0)")
    ev_parser.add_argument("--ai", type=str, default=None, help="Natural language event text to classify with local Ollama")
    ev_parser.add_argument("--model", type=str, default=None, help="Local Ollama model name (e.g. lfm2.5:8b)")
    ev_parser.add_argument("--no-confirm", action="store_true", help="Bypass interactive approval (for automated tests)")

    # Command: classify-event
    cls_parser = subparsers.add_parser("classify-event", help="Parse and inspect natural language event text with local Ollama")
    cls_parser.add_argument("--db", type=str, default=argparse.SUPPRESS, help="Database file path")
    cls_parser.add_argument("text", type=str, help="Natural language life event description")
    cls_parser.add_argument("--model", type=str, default=None, help="Local Ollama model name")

    # Command: list-events
    list_ev_parser = subparsers.add_parser("list-events", help="List recorded life events for an experiment")
    list_ev_parser.add_argument("--db", type=str, default=argparse.SUPPRESS, help="Database file path")
    list_ev_parser.add_argument("--experiment-id", type=int, required=True, help="Target experiment ID")

    # Command: edit-event
    edit_ev_parser = subparsers.add_parser("edit-event", help="Edit an existing life event")
    edit_ev_parser.add_argument("--db", type=str, default=argparse.SUPPRESS, help="Database file path")
    edit_ev_parser.add_argument("--event-id", type=int, required=True, help="ID of the event to edit")
    edit_ev_parser.add_argument("--type", choices=[e.value for e in EventType], default=None, help="New event type")
    edit_ev_parser.add_argument("--date", type=str, default=None, help="New event date (YYYY-MM-DD)")
    edit_ev_parser.add_argument("--desc", type=str, default=None, help="New event description")
    edit_ev_parser.add_argument("--time", type=str, default=None, help="New event time (HH:MM[:SS])")
    edit_ev_parser.add_argument("--weight", type=float, default=None, help="New relative weight")
    edit_ev_parser.add_argument("--validation", action="store_true", default=None, help="Set as held-out validation event")
    edit_ev_parser.add_argument("--training", action="store_true", default=None, help="Set as training event")
    edit_ev_parser.add_argument("--interactive", action="store_true", help="Interactively edit event fields")

    # Command: delete-event
    del_ev_parser = subparsers.add_parser("delete-event", help="Delete a life event by its ID")
    del_ev_parser.add_argument("--db", type=str, default=argparse.SUPPRESS, help="Database file path")
    del_ev_parser.add_argument("--event-id", type=int, required=True, help="ID of the event to delete")
    del_ev_parser.add_argument("--yes", action="store_true", help="Bypass deletion confirmation prompt")

    # Command: score
    score_parser = subparsers.add_parser("score", help="Score candidate charts against recorded life events")
    score_parser.add_argument("--experiment-id", type=int, required=True, help="Experiment ID")

    # Command: rank
    rank_parser = subparsers.add_parser("rank", help="Rank candidate times, show top scores, and identify regions")
    rank_parser.add_argument("--experiment-id", type=int, required=True, help="Experiment ID")
    rank_parser.add_argument("--top", type=int, default=10, help="Number of top candidates to display (default: 10)")

    # Command: refine
    refine_parser = subparsers.add_parser("refine", help="Refine search interval and generate 120 new candidate charts")
    refine_parser.add_argument("--experiment-id", type=int, required=True, help="Parent experiment ID")
    refine_parser.add_argument("--start-time", required=True, help="New start time (HH:MM[:SS])")
    refine_parser.add_argument("--end-time", required=True, help="New end time (HH:MM[:SS])")
    refine_parser.add_argument("--count", type=int, default=120, help="Number of refined candidates (default: 120)")

    # Command: validate
    val_parser = subparsers.add_parser("validate", help="Run empirical validation on held-out events vs random baseline")
    val_parser.add_argument("--experiment-id", type=int, required=True, help="Experiment ID")
    val_parser.add_argument("--samples", type=int, default=50, help="Random candidate baseline samples (default: 50)")

    # Command: report
    rep_parser = subparsers.add_parser("report", help="Display or save formatted research report")
    rep_parser.add_argument("--experiment-id", type=int, required=True, help="Experiment ID")
    rep_parser.add_argument("--output", type=str, default=None, help="Optional file path to save report text")

    # Command: export
    exp_parser = subparsers.add_parser("export", help="Export experiment data to JSON or CSV")
    exp_parser.add_argument("--experiment-id", type=int, required=True, help="Experiment ID")
    exp_parser.add_argument("--format", choices=["json", "csv"], default="json", help="Export format")
    exp_parser.add_argument("--output", required=True, help="Output file path")

    # Command: reset-db
    reset_parser = subparsers.add_parser("reset-db", help="Reset and clear all research experiments and data")
    reset_parser.add_argument("--yes", action="store_true", help="Bypass confirmation prompt")

    return parser


def run_generate(args: argparse.Namespace) -> int:
    """Execute candidate generation and optional chart calculation/storage."""
    try:
        if (args.calculate_charts or args.save_db) and (args.lat is None or args.lon is None):
            print("Error: Both --lat and --lon are required when calculating charts or saving to database.", file=sys.stderr)
            return 1

        if args.lat is not None or args.lon is not None:
            if args.lat is None or args.lon is None:
                print("Error: Both --lat and --lon must be provided together.", file=sys.stderr)
                return 1
            validate_coordinates(args.lat, args.lon)

        start_dt = parse_datetime_with_tz(args.date, args.start_time, args.timezone)
        end_dt = parse_datetime_with_tz(args.date, args.end_time, args.timezone)

        is_inclusive = (args.endpoint_policy == "inclusive")
        candidates = generate_candidate_times(
            start_dt=start_dt,
            end_dt=end_dt,
            num_candidates=args.count,
            endpoint=is_inclusive,
        )

        charts_data = None
        if args.calculate_charts or args.save_db:
            print(f"Calculating {len(candidates)} astrological charts with PyJHora...")
            charts_data = generate_candidate_charts(
                candidate_timestamps=candidates,
                latitude=args.lat,
                longitude=args.lon,
            )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    total_delta = end_dt - start_dt
    step = total_delta / (args.count - 1) if args.count > 1 else total_delta
    iso_candidates = candidates_to_iso(candidates)

    print("=" * 65)
    print("  BIRTH TIME RESEARCH - CANDIDATE TIME GENERATION")
    print("=" * 65)
    print(f"  Subject ID:         {args.subject_id}")
    print(f"  Birth Date:         {args.date}")
    print(f"  Timezone:           {args.timezone} ({start_dt.tzinfo})")
    if args.lat is not None and args.lon is not None:
        print(f"  Coordinates:        Lat {args.lat:.4f}, Lon {args.lon:.4f}")
    print(f"  Interval Start:     {start_dt.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print(f"  Interval End:       {end_dt.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print(f"  Total Duration:     {total_delta}")
    print(f"  Step Size:          {step}")
    print(f"  Candidate Count:    {len(candidates)} (Strictly unique: {len(set(candidates)) == len(candidates)})")
    print("=" * 65)

    if args.show_all:
        print("\nAll Candidate Times:")
        for idx, cand in enumerate(candidates, start=1):
            print(f"  [{idx:3d}] {cand.isoformat()}")
    else:
        print("\nCandidate Sample (first 5 and last 5):")
        for idx in range(min(5, len(candidates))):
            print(f"  [{idx+1:3d}] {candidates[idx].isoformat()}")
        if len(candidates) > 10:
            print("  ...")
            for idx in range(len(candidates) - 5, len(candidates)):
                print(f"  [{idx+1:3d}] {candidates[idx].isoformat()}")

    if charts_data:
        first_c = charts_data[0]
        last_c = charts_data[-1]
        print("\nAstrological Chart Summary (PyJHora):")
        print(f"  Calculated Charts:  {len(charts_data)}")
        print(f"  First Candidate:    Lagna {first_c.lagna.sign_name} {first_c.lagna.degree_in_sign:.2f}° "
              f"(Nakshatra #{first_c.lagna.nakshatra}, Pada {first_c.lagna.pada})")
        print(f"  Final Candidate:    Lagna {last_c.lagna.sign_name} {last_c.lagna.degree_in_sign:.2f}° "
              f"(Nakshatra #{last_c.lagna.nakshatra}, Pada {last_c.lagna.pada})")

        lagna_signs = [c.lagna.sign_name for c in charts_data]
        unique_signs = list(dict.fromkeys(lagna_signs))
        print(f"  Lagna Signs Spanned: {' -> '.join(unique_signs)}")

        print("  Planetary Placements (Candidate #1):")
        for p_name, p_pos in first_c.planets.items():
            retro_str = " (R)" if p_pos.is_retrograde else ""
            print(f"    - {p_name:<8}: {p_pos.sign_name:<11} {p_pos.degree_in_sign:5.2f}°{retro_str}")

    # Save to SQLite database if requested
    exp_id = None
    db_path = getattr(args, "db", None) or DEFAULT_DB_PATH
    if args.save_db:
        exp_id = create_experiment(
            subject_id=args.subject_id,
            date_of_birth=args.date,
            birthplace=args.birthplace,
            latitude=args.lat,
            longitude=args.lon,
            timezone=args.timezone,
            earliest_time=args.start_time,
            latest_time=args.end_time,
            endpoint_policy=args.endpoint_policy,
            candidate_count=len(candidates),
            db_path=db_path,
        )
        if charts_data:
            save_candidate_charts(exp_id, charts_data, db_path=db_path)
        print(f"\n[Database] Experiment #{exp_id} and {len(candidates)} charts saved to SQLite.")

    if args.output:
        data: Dict[str, Any] = {
            "experiment_id": exp_id,
            "subject_id": args.subject_id,
            "date": args.date,
            "timezone": str(start_dt.tzinfo),
            "start_time": start_dt.isoformat(),
            "end_time": end_dt.isoformat(),
            "num_candidates": len(candidates),
            "step_seconds": step.total_seconds(),
            "candidates": iso_candidates,
        }
        if charts_data:
            data["charts"] = [c.to_dict() for c in charts_data]

        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"\nSaved {len(candidates)} candidate {'charts and ' if charts_data else ''}timestamps to: {args.output}")

    return 0


def prompt_with_default(prompt_text: str, default: Optional[str] = None) -> str:
    """Prompt the user with an optional default value."""
    if default is not None:
        raw = input(f"{prompt_text} [{default}]: ").strip()
        return raw if raw else default
    while True:
        raw = input(f"{prompt_text}: ").strip()
        if raw:
            return raw
        print("  Input cannot be empty. Please enter a value.")


def run_interactive() -> int:
    """Ask the user for subject details and birth interval interactively."""
    print("=" * 65)
    print("  BIRTH TIME RECTIFICATION ENGINE - NEW RESEARCH EXPERIMENT")
    print("=" * 65)
    print("Please provide the subject and birth-time search interval.\n")

    subject_id = prompt_with_default("Subject Name or Research ID (optional)", default="Subject-001")
    birthplace = prompt_with_default("Birthplace Name (e.g. Jaipur, Rajasthan, India)", default="")
    date_str = prompt_with_default("Date of Birth (YYYY-MM-DD, e.g. 2003-05-14)")
    lat_str = prompt_with_default("Latitude (e.g. 26.9124)")
    lon_str = prompt_with_default("Longitude (e.g. 75.7873)")
    tz_str = prompt_with_default("Timezone (IANA name, e.g. Asia/Kolkata)", default="Asia/Kolkata")

    print("\nBirth-Time Search Interval:")
    start_time = prompt_with_default("Earliest possible birth time (HH:MM:SS or HH:MM, e.g. 21:00:00)")
    end_time = prompt_with_default("Latest possible birth time (HH:MM:SS or HH:MM, e.g. 22:00:00)")
    inclusive_str = prompt_with_default("Include interval endpoints (inclusive)? (y/n)", default="y").lower()
    endpoint_policy = "inclusive" if inclusive_str.startswith("y") else "exclusive"

    calc_charts_str = prompt_with_default("Calculate 120 Kundalis / Divisional Charts (D1, D9, D60, D10)? (y/n)", default="y").lower()
    calculate_charts = calc_charts_str.startswith("y")

    save_db_str = prompt_with_default("Save experiment and charts to SQLite database? (y/n)", default="y").lower()
    save_db = save_db_str.startswith("y")

    output_file = prompt_with_default("Path to save JSON export (leave empty to skip)", default="").strip() or None

    try:
        lat = float(lat_str)
        lon = float(lon_str)
    except ValueError:
        print("Error: Latitude and Longitude must be valid numbers.", file=sys.stderr)
        return 1

    args = argparse.Namespace(
        command="generate",
        subject_id=subject_id,
        birthplace=birthplace if birthplace else None,
        date=date_str,
        start_time=start_time,
        end_time=end_time,
        timezone=tz_str,
        lat=lat,
        lon=lon,
        count=120,
        endpoint_policy=endpoint_policy,
        calculate_charts=calculate_charts,
        save_db=save_db,
        output=output_file,
        show_all=False,
    )

    print("\nStarting candidate generation and chart computation...\n")
    return run_generate(args)


def run_add_event(args: argparse.Namespace) -> int:
    """Record a life event in the database, with optional local AI classification."""
    db_path = getattr(args, "db", None) or DEFAULT_DB_PATH
    exp = get_experiment(args.experiment_id, db_path=db_path)
    if not exp:
        print(f"Error: Experiment #{args.experiment_id} not found.", file=sys.stderr)
        return 1

    ev_type = args.type
    ev_date = args.date
    ev_desc = args.desc
    ev_weight = args.weight
    is_validation = args.validation

    # If --ai natural language description is provided
    if getattr(args, "ai", None):
        print("\n[Local Ollama] Parsing event statement using local AI model...")
        try:
            classification = classify_event_text(args.ai, model=args.model)
        except OllamaServiceError as err:
            print(f"\n[AI Error] {err}", file=sys.stderr)
            print("Fallback: Please use manual flags (--type, --date, --desc) or ensure Ollama is running.", file=sys.stderr)
            return 1
        except Exception as exc:
            print(f"\n[AI Error] Failed to parse event text: {exc}", file=sys.stderr)
            return 1

        ev_type = classification.event_type or EventType.OTHER.value
        ev_date = classification.event_date
        ev_desc = classification.description

        if classification.clarification_needed:
            print("\n[Ollama Notice] Clarification required:")
            if classification.clarification_prompt:
                print(f"  • {classification.clarification_prompt}")

            # If date is missing, ask interactively
            if not ev_date:
                try:
                    raw_input_date = input("Enter exact event date (YYYY-MM-DD): ").strip()
                    if raw_input_date:
                        ev_date = raw_input_date
                except EOFError:
                    pass

        print("\n" + "=" * 70)
        print(f"  LOCAL AI EVENT CLASSIFICATION PROPOSAL (Model: {classification.model_used})")
        print("=" * 70)
        print(f"  • Event Type:       {ev_type}")
        print(f"  • Event Date:       {ev_date or '[MISSING - MUST SPECIFY]'}")
        print(f"  • Description:      {ev_desc}")
        print(f"  • Model Confidence: {classification.confidence:.2f}")
        print(f"  • Dataset Role:     {'Held-out Validation' if is_validation else 'Training (default)'}")
        print(f"  • Weight:           {ev_weight}")
        print("=" * 70)

        if not ev_date:
            print("Error: Event cannot be saved without an exact date (YYYY-MM-DD).", file=sys.stderr)
            return 1

        # Strict human-in-the-loop review
        if not getattr(args, "no_confirm", False):
            try:
                choice = input("\nApprove and save to database? [Y/n/edit]: ").strip().lower()
                if choice == "n":
                    print("Cancelled by user. Event was NOT saved.")
                    return 0
                elif choice.startswith("e"):
                    edited_type = input(f"Event type [{ev_type}]: ").strip()
                    if edited_type:
                        ev_type = edited_type
                    edited_date = input(f"Event date [{ev_date}]: ").strip()
                    if edited_date:
                        ev_date = edited_date
                    edited_desc = input(f"Description [{ev_desc}]: ").strip()
                    if edited_desc:
                        ev_desc = edited_desc
                    edited_val = input(f"Held-out validation event? (y/n) [{'y' if is_validation else 'n'}]: ").strip().lower()
                    if edited_val:
                        is_validation = edited_val.startswith("y")
            except EOFError:
                pass
    else:
        # Manual entry validation
        if not ev_type or not ev_date or not ev_desc:
            print(
                "Error: When not using --ai, --type, --date, and --desc are all required.\n"
                "Example manual:\n"
                "  python main.py add-event --experiment-id 1 --type Marriage --date 2025-01-10 --desc 'Wedding in Jaipur'\n"
                "Example AI-assisted:\n"
                "  python main.py add-event --experiment-id 1 --ai 'Got married in Jaipur on 2025-01-10'",
                file=sys.stderr,
            )
            return 1

    try:
        ev = LifeEvent(
            experiment_id=args.experiment_id,
            event_type=ev_type,
            event_date=ev_date,
            event_time=args.time,
            description=ev_desc,
            is_training=(not is_validation),
            weight=ev_weight,
        )
        ev_id = save_event(
            experiment_id=ev.experiment_id,
            event_type=ev.event_type,
            event_date=ev.event_date,
            event_time=ev.event_time,
            description=ev.description,
            is_training=ev.is_training,
            weight=ev.weight,
            db_path=db_path,
        )
        role = "Held-out Validation" if is_validation else "Training"
        print(f"\n[Saved] Event #{ev_id} [{role}]: {ev.event_type} on {ev.event_date} - '{ev.description}'")
        return 0
    except Exception as exc:
        print(f"Error adding event: {exc}", file=sys.stderr)
        return 1


def run_classify_event(args: argparse.Namespace) -> int:
    """Parse and inspect natural language event text with local Ollama."""
    print(f"\n[Local Ollama] Parsing text: \"{args.text}\"...")
    try:
        res = classify_event_text(args.text, model=args.model)
        print("\n" + "=" * 70)
        print(f"  AI CLASSIFICATION PROPOSAL (Model: {res.model_used})")
        print("=" * 70)
        print(f"  • Event Type:           {res.event_type}")
        print(f"  • Event Date:           {res.event_date or '[None / Ambiguous]'}")
        print(f"  • Description:          {res.description}")
        print(f"  • Confidence:           {res.confidence:.2f}")
        print(f"  • Clarification Needed: {res.clarification_needed}")
        if res.clarification_prompt:
            print(f"  • Clarification Prompt: {res.clarification_prompt}")
        print("=" * 70)
        return 0
    except OllamaServiceError as err:
        print(f"[Ollama Error] {err}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error classifying event: {exc}", file=sys.stderr)
        return 1


def run_list_events(args: argparse.Namespace) -> int:
    """Display all events recorded for an experiment."""
    db_path = getattr(args, "db", None) or DEFAULT_DB_PATH
    exp = get_experiment(args.experiment_id, db_path=db_path)
    if not exp:
        print(f"Error: Experiment #{args.experiment_id} not found.", file=sys.stderr)
        return 1

    events = get_events(args.experiment_id, db_path=db_path)
    if not events:
        print(f"No events found for Experiment #{args.experiment_id}.")
        return 0

    print(f"\nRecorded Life Events for Experiment #{args.experiment_id} ({len(events)} total):")
    print(f"  {'ID':<5} {'Role':<12} {'Date':<12} {'Type':<18} {'Weight':<8} {'Description'}")
    print("  " + "-" * 75)
    for ev in events:
        role = "Training" if ev["is_training"] else "Validation"
        print(f"  {ev['id']:<5} {role:<12} {ev['event_date']:<12} {ev['event_type']:<18} {ev['weight']:<8.1f} {ev['description']}")
    print()
    return 0


def run_edit_event(args: argparse.Namespace) -> int:
    """Edit an existing life event interactively or via flags."""
    db_path = getattr(args, "db", None) or DEFAULT_DB_PATH
    ev = get_event_by_id(args.event_id, db_path=db_path)
    if not ev:
        print(f"Error: Event #{args.event_id} not found.", file=sys.stderr)
        return 1

    ev_type = args.type
    ev_date = args.date
    ev_desc = args.desc
    ev_time = args.time
    ev_weight = args.weight

    is_training = None
    if getattr(args, "training", False):
        is_training = True
    elif getattr(args, "validation", False):
        is_training = False

    # If interactive flag or if no edit flags were passed, prompt interactively
    no_flags = (
        args.type is None
        and args.date is None
        and args.desc is None
        and args.time is None
        and args.weight is None
        and is_training is None
    )

    if getattr(args, "interactive", False) or no_flags:
        print(f"\nEditing Event #{ev['id']} (Experiment #{ev['experiment_id']}):")
        print("Press Enter to keep the current value shown in [brackets].\n")

        try:
            new_type_in = input(f"Event Type [{ev['event_type']}]: ").strip()
            if new_type_in:
                ev_type = new_type_in

            new_date_in = input(f"Event Date [{ev['event_date']}]: ").strip()
            if new_date_in:
                ev_date = new_date_in

            new_desc_in = input(f"Description [{ev['description']}]: ").strip()
            if new_desc_in:
                ev_desc = new_desc_in

            curr_role = "Training" if ev["is_training"] else "Validation"
            new_role_in = input(f"Role (train/val) [{curr_role}]: ").strip().lower()
            if new_role_in:
                is_training = new_role_in.startswith("t")

            new_weight_in = input(f"Weight [{ev['weight']}]: ").strip()
            if new_weight_in:
                try:
                    ev_weight = float(new_weight_in)
                except ValueError:
                    print("Warning: Invalid weight, keeping current value.", file=sys.stderr)
        except EOFError:
            pass

    # Validate date if updated
    if ev_date is not None:
        from datetime import datetime
        try:
            datetime.strptime(ev_date.strip(), "%Y-%m-%d")
        except ValueError:
            print(f"Error: Invalid date '{ev_date}'. Format must be YYYY-MM-DD.", file=sys.stderr)
            return 1

    success = update_event(
        event_id=args.event_id,
        event_type=ev_type,
        event_date=ev_date,
        event_time=ev_time,
        description=ev_desc,
        is_training=is_training,
        weight=ev_weight,
        db_path=db_path,
    )

    if success:
        updated = get_event_by_id(args.event_id, db_path=db_path)
        role = "Training" if updated["is_training"] else "Validation"
        print(f"\n[Updated] Event #{args.event_id} [{role}]: {updated['event_type']} on {updated['event_date']} - '{updated['description']}' (Weight: {updated['weight']})")
        return 0
    else:
        print(f"Failed to update Event #{args.event_id}.", file=sys.stderr)
        return 1


def run_delete_event(args: argparse.Namespace) -> int:
    """Delete a life event by ID."""
    db_path = getattr(args, "db", None) or DEFAULT_DB_PATH
    ev = get_event_by_id(args.event_id, db_path=db_path)
    if not ev:
        print(f"Error: Event #{args.event_id} not found.", file=sys.stderr)
        return 1

    if not getattr(args, "yes", False):
        try:
            confirm = input(f"Are you sure you want to delete Event #{ev['id']} ({ev['event_type']} on {ev['event_date']})? (y/N): ").strip().lower()
            if not confirm.startswith("y"):
                print("Deletion cancelled.")
                return 0
        except EOFError:
            pass

    deleted = delete_event(args.event_id, db_path=db_path)
    if deleted:
        print(f"\n[Deleted] Event #{args.event_id} successfully removed.")
        return 0
    else:
        print(f"Failed to delete Event #{args.event_id}.", file=sys.stderr)
        return 1


def run_score(args: argparse.Namespace) -> int:
    """Score candidate charts against recorded life events."""
    db_path = getattr(args, "db", None) or DEFAULT_DB_PATH
    exp = get_experiment(args.experiment_id, db_path=db_path)
    if not exp:
        print(f"Error: Experiment #{args.experiment_id} not found.", file=sys.stderr)
        return 1

    charts = get_candidate_charts(args.experiment_id, db_path=db_path)
    if not charts:
        print(f"Error: No candidate charts found for experiment #{args.experiment_id}.", file=sys.stderr)
        return 1

    events_raw = get_events(args.experiment_id, db_path=db_path)
    if not events_raw:
        print(f"Error: No events recorded for experiment #{args.experiment_id}. Use 'add-event' first.", file=sys.stderr)
        return 1

    training_events = [LifeEvent.from_dict(e) for e in events_raw if e["is_training"]]
    validation_events = [LifeEvent.from_dict(e) for e in events_raw if not e["is_training"]]

    print(f"Evaluating Experiment #{args.experiment_id} ({len(charts)} candidate charts)...")
    if training_events:
        train_scores = score_all_candidates(charts, training_events)
        save_candidate_scores(args.experiment_id, [s.to_dict() for s in train_scores], "training", db_path=db_path)
        print(f"  Scored {len(train_scores)} candidates against {len(training_events)} training events.")

    if validation_events:
        val_scores = score_all_candidates(charts, validation_events)
        save_candidate_scores(args.experiment_id, [s.to_dict() for s in val_scores], "validation", db_path=db_path)
        print(f"  Scored {len(val_scores)} candidates against {len(validation_events)} held-out validation events.")

    return run_rank(argparse.Namespace(experiment_id=args.experiment_id, top=10, db=db_path))


def run_rank(args: argparse.Namespace) -> int:
    """Display ranked candidate times, rule attribution, and candidate regions."""
    db_path = getattr(args, "db", None) or DEFAULT_DB_PATH
    train_scores = get_candidate_scores(args.experiment_id, "training", db_path=db_path)
    if not train_scores:
        print(f"No scores found for experiment #{args.experiment_id}. Run 'score' first.")
        return 1

    charts = get_candidate_charts(args.experiment_id, db_path=db_path)
    score_objs = [CandidateScore(
        candidate_id=s["candidate_id"],
        total_score=s["total_score"],
        event_scores=s.get("breakdown", {}).get("event_scores", {}),
        matched_rules=[],
        unmatched_rules=[],
        unevaluated_events=[],
    ) for s in train_scores]

    regions = identify_high_scoring_regions(score_objs, charts, top_k_regions=3)

    print("\n" + "=" * 70)
    print(f"  CANDIDATE RANKING (EXPERIMENT #{args.experiment_id}) - TOP {args.top}")
    print("=" * 70)
    print(f"  {'Rank':<5} {'ID':<5} {'Local Time':<15} {'Lagna Sign':<12} {'Degree':<8} {'Score':<8}")
    print("  " + "-" * 60)

    for rank, s in enumerate(train_scores[:args.top], start=1):
        print(f"  {rank:<5} {s['candidate_id']:<5} {s['birth_time_local']:<15} "
              f"{s['lagna_sign_name']:<12} {s['lagna_degree']:<8.2f} {s['total_score']:<8.2f}")

    print("\n  IDENTIFIED HIGH-SCORING CANDIDATE REGIONS:")
    for reg in regions:
        print(f"    Region #{reg.region_id}: Window [{reg.start_time} - {reg.end_time}] "
              f"| Spanning {reg.candidate_count} candidates | Peak Candidate #{reg.peak_candidate_id} "
              f"(Score: {reg.peak_score:.2f}, Mean: {reg.mean_score:.2f})")
    print("=" * 70)
    return 0


def run_refine(args: argparse.Namespace) -> int:
    """Execute interval refinement creating a child experiment."""
    db_path = getattr(args, "db", None) or DEFAULT_DB_PATH
    try:
        child_id = create_refined_experiment(
            parent_experiment_id=args.experiment_id,
            start_time=args.start_time,
            end_time=args.end_time,
            candidate_count=args.count,
            db_path=db_path,
        )
        print(f"\n[Refinement Success] Created child experiment #{child_id} (Refinement of #{args.experiment_id})")
        print(f"Generated and scored {args.count} candidate charts across interval [{args.start_time} - {args.end_time}].")
        return run_rank(argparse.Namespace(experiment_id=child_id, top=10, db=db_path))
    except Exception as exc:
        print(f"Error refining experiment: {exc}", file=sys.stderr)
        return 1


def run_validate(args: argparse.Namespace) -> int:
    """Run empirical validation report comparing top candidate to random baselines."""
    db_path = getattr(args, "db", None) or DEFAULT_DB_PATH
    try:
        summary = validate_experiment(
            experiment_id=args.experiment_id,
            num_random_samples=args.samples,
            db_path=db_path,
        )
        print(format_research_report(args.experiment_id, validation_summary=summary, db_path=db_path))
        return 0
    except Exception as exc:
        print(f"Error during validation: {exc}", file=sys.stderr)
        return 1


def run_report(args: argparse.Namespace) -> int:
    """Print or save full research report."""
    db_path = getattr(args, "db", None) or DEFAULT_DB_PATH
    if args.output:
        out_path = Path(args.output)
        save_research_report(args.experiment_id, out_path, db_path=db_path)
        print(f"Saved research report to: {out_path}")
    else:
        report_text = format_research_report(args.experiment_id, db_path=db_path)
        print(report_text)
    return 0


def run_export(args: argparse.Namespace) -> int:
    """Export experiment data to JSON or CSV."""
    db_path = getattr(args, "db", None) or DEFAULT_DB_PATH
    try:
        if args.format == "json":
            out = export_experiment_json(args.experiment_id, args.output, db_path=db_path)
        else:
            out = export_experiment_csv(args.experiment_id, args.output, db_path=db_path)
        print(f"Successfully exported experiment #{args.experiment_id} to: {out}")
        return 0
    except Exception as exc:
        print(f"Error exporting experiment: {exc}", file=sys.stderr)
        return 1


def run_list_experiments(args: argparse.Namespace) -> int:
    """List all experiments in database."""
    db_path = getattr(args, "db", None) or DEFAULT_DB_PATH
    exps = list_experiments(db_path=db_path)
    if not exps:
        print("No experiments found in database.")
        return 0

    print(f"\nFound {len(exps)} Experiments in Database:")
    print(f"  {'ID':<5} {'Subject ID':<15} {'DOB':<12} {'Interval':<22} {'Parent':<8} {'Created At'}")
    print("  " + "-" * 75)
    for e in exps:
        parent_str = f"#{e['parent_experiment_id']}" if e['parent_experiment_id'] else "None"
        interval_str = f"{e['earliest_time']} - {e['latest_time']}"
        print(f"  {e['id']:<5} {e['subject_id']:<15} {e['date_of_birth']:<12} {interval_str:<22} {parent_str:<8} {e['created_at']}")
    print()
    return 0


def run_delete_experiment(args: argparse.Namespace) -> int:
    """Delete an experiment and its associated charts, events, and scores."""
    db_path = getattr(args, "db", None) or DEFAULT_DB_PATH
    exp = get_experiment(args.experiment_id, db_path=db_path)
    if not exp:
        print(f"Error: Experiment #{args.experiment_id} not found.", file=sys.stderr)
        return 1

    if not getattr(args, "yes", False):
        try:
            confirm = input(
                f"Are you sure you want to permanently delete Experiment #{exp['id']} "
                f"({exp['subject_id']} - {exp['earliest_time']} to {exp['latest_time']}) "
                f"and all its calculated charts and scores? (y/N): "
            ).strip().lower()
            if not confirm.startswith("y"):
                print("Deletion cancelled.")
                return 0
        except EOFError:
            pass

    deleted = delete_experiment(args.experiment_id, db_path=db_path)
    if deleted:
        print(f"\n[Deleted] Experiment #{args.experiment_id} successfully removed.")
        return 0
    else:
        print(f"Failed to delete Experiment #{args.experiment_id}.", file=sys.stderr)
        return 1


def run_reset_db(args: argparse.Namespace) -> int:
    """Clear database and reinitialize clean tables."""
    db_path = getattr(args, "db", None) or DEFAULT_DB_PATH
    db_file = Path(db_path)
    if not args.yes:
        try:
            confirm = input(f"Are you sure you want to permanently reset database '{db_file}'? (y/N): ").strip().lower()
            if not confirm.startswith("y"):
                print("Database reset cancelled.")
                return 0
        except EOFError:
            pass

    if db_file.exists():
        db_file.unlink()
    init_db(db_path)
    print(f"Database reset successfully. Clean slate initialized at: {db_file}")
    print("All subsequent experiments will start fresh at ID #1.")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    """Main CLI entrypoint."""
    parser = create_parser()
    if argv is None:
        argv = sys.argv[1:]

    if not argv:
        parser.print_help()
        return 0

    args = parser.parse_args(argv)
    if args.command == "generate":
        return run_generate(args)
    elif args.command == "interactive":
        return run_interactive()
    elif args.command == "list-experiments":
        return run_list_experiments(args)
    elif args.command == "delete-experiment":
        return run_delete_experiment(args)
    elif args.command == "reset-db":
        return run_reset_db(args)
    elif args.command == "add-event":
        return run_add_event(args)
    elif args.command == "classify-event":
        return run_classify_event(args)
    elif args.command == "list-events":
        return run_list_events(args)
    elif args.command == "edit-event":
        return run_edit_event(args)
    elif args.command == "delete-event":
        return run_delete_event(args)
    elif args.command == "score":
        return run_score(args)
    elif args.command == "rank":
        return run_rank(args)
    elif args.command == "refine":
        return run_refine(args)
    elif args.command == "validate":
        return run_validate(args)
    elif args.command == "report":
        return run_report(args)
    elif args.command == "export":
        return run_export(args)

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
