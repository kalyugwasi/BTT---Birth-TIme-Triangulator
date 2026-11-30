# Birth Time Triangulator

Birth Time Triangulator is a local command-line application for exploring possible birth times within a known interval. It can calculate candidate charts, record dated life events, score and rank candidates, refine a promising interval, and export results for personal research.

All records stay on your computer unless you choose to share an export.

> **Important:** This tool supports personal research and exploration only. It does not establish a birth time and does not provide medical, legal, financial, or other professional advice.

## Features

- Generate evenly spaced candidate birth times for a chosen interval
- Calculate D1, D9, D10, and D60 charts for candidates
- Save experiments, charts, scores, and life events in a local SQLite database
- Record, edit, and remove dated life events
- Score and rank candidate charts against recorded events
- Narrow an interval and create a refined experiment
- Compare a top result with a random baseline
- Produce readable reports and JSON or CSV exports
- Optionally classify event text with a locally running Ollama model

## Requirements

- Python 3.10 or later
- `pip`
- Internet access during the initial dependency installation
- Optional: [Ollama](https://ollama.com/) for local AI-assisted event classification

## Installation

Clone or download the project, then run these commands from the project folder.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

Confirm the installation:

```bash
python main.py --help
```

## Quick start

The easiest way to begin is the interactive workflow:

```bash
python main.py interactive
```

It asks for a subject identifier, birth date, location, timezone, possible time range, and whether to calculate and save charts.

For a scripted run, use `generate`:

```bash
python main.py generate \
  --subject-id "Anonymous-001" \
  --birthplace "Jaipur, Rajasthan, India" \
  --date 2000-01-01 \
  --start-time 09:00 \
  --end-time 10:00 \
  --timezone Asia/Kolkata \
  --lat 26.9124 \
  --lon 75.7873 \
  --calculate-charts \
  --save-db
```

The command prints the generated candidates and saves the experiment locally. Note the experiment ID shown in the output; later commands use it.

## Typical workflow

### 1. Create an experiment

Run `interactive` or `generate` as shown above. Use a pseudonym for `--subject-id` whenever possible.

### 2. Add documented events

Add a dated event to an experiment. Use a specific, factual description.

```bash
python main.py add-event \
  --experiment-id 1 \
  --type "Education" \
  --date 2020-07-15 \
  --desc "Completed undergraduate degree"
```

To keep an event separate for later validation, add `--validation`:

```bash
python main.py add-event \
  --experiment-id 1 \
  --type "Relocation" \
  --date 2022-08-01 \
  --desc "Moved to a new city" \
  --validation
```

List the saved events at any time:

```bash
python main.py list-events --experiment-id 1
```

### 3. Score and rank candidates

```bash
python main.py score --experiment-id 1
python main.py rank --experiment-id 1 --top 10
```

### 4. Refine a promising time range

Create a more focused follow-up experiment from an existing one:

```bash
python main.py refine \
  --experiment-id 1 \
  --start-time 09:18:00 \
  --end-time 09:26:00
```

### 5. Review or export results

```bash
python main.py report --experiment-id 1
python main.py validate --experiment-id 1 --samples 50
python main.py export --experiment-id 1 --format json --output exports/experiment-1.json
```

Use `--format csv` to create a spreadsheet-friendly export. The export folder is intentionally ignored by Git.

## Command reference

| Command | Purpose |
| --- | --- |
| `interactive` | Start the guided workflow. |
| `generate` | Create candidate times, optionally calculate charts, save an experiment, or write JSON output. |
| `list-experiments` | List saved experiments. |
| `add-event` | Add a documented life event. |
| `classify-event` | Review an event classification using a local Ollama model. |
| `list-events` | List events for an experiment. |
| `edit-event` | Update a saved event. |
| `delete-event` | Permanently remove an event. |
| `score` | Score charts against recorded events. |
| `rank` | Display the highest-scoring candidate charts. |
| `refine` | Create a narrower follow-up experiment. |
| `validate` | Compare the leading candidate with a random baseline. |
| `report` | Display or save a readable report. |
| `export` | Export an experiment as JSON or CSV. |
| `delete-experiment` | Permanently remove one experiment and its related data. |
| `reset-db` | Permanently clear all locally saved experiments. |

For options and examples for any command, run:

```bash
python main.py <command> --help
```

## Optional local AI classification

If Ollama is installed and running locally, the application can help structure a natural-language event statement. No API key is required.

```bash
python main.py add-event \
  --experiment-id 1 \
  --ai "I moved to Mumbai for university in August 2022" \
  --model lfm2.5:8b
```

Review the proposed result before saving it. You can always enter events manually instead.

## Privacy and data handling

Birth information, locations, event descriptions, and exports can be highly sensitive.

- Data is stored locally in `birth_time_research/data/` by default.
- Use a pseudonym rather than a full name for the subject ID.
- The included `.gitignore` excludes local databases, candidate files, exports, reports, credentials, and virtual environments.
- Save sensitive exports under `exports/`, `reports/`, `output/`, `outputs/`, or `results/` so Git will ignore them.
- Do not commit or upload your database or exports to a public repository.

To use a different database location, pass `--db` before the command:

```bash
python main.py --db /path/to/private-data.db list-experiments
```

## Data deletion

These commands permanently delete local data. Check the experiment ID carefully before confirming.

```bash
python main.py delete-experiment --experiment-id 1
python main.py reset-db
```

## Troubleshooting

**`ModuleNotFoundError` or an import error**

Activate the virtual environment and reinstall dependencies:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Charts cannot be calculated**

When using `--calculate-charts` or `--save-db`, provide both `--lat` and `--lon`.

**Local AI classification is unavailable**

Ollama is optional. Add events with `--type`, `--date`, and `--desc`, or start Ollama locally before using `--ai`.

**Need a full list of options**

```bash
python main.py --help
```

## Testing

Run the test suite after installing dependencies:

```bash
python -m pytest
```
