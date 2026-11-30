# Birth Time Rectification Research Engine (Phases 1 - 7)

A modular, empirical research tool for Birth Time Rectification (BTR) following disciplined scientific, statistical, and astrological research standards.

## Complete Architecture (Phases 1 - 7)

```
birth_time_research/
├── data/
│   ├── db.py                  # SQLite persistence layer and JSON/CSV exporters
│   └── research.db            # SQLite database storing experiments, charts, events, and scores
├── engine/
│   ├── chart_generator.py     # Astrological chart calculation (PyJHora & Swiss Ephemeris)
│   ├── chart_features.py      # Feature extraction (houses, lords, aspects, conjunctions)
│   └── time_search.py         # Timezone conversion, interval validation, & candidate generation
├── events/
│   ├── event_schema.py        # Life-event schema & validation (training vs held-out)
│   ├── event_rules.py         # Deterministic Parashari astrological correlation rules
│   ├── event_scoring.py       # Transparent candidate scoring engine with rule attribution
│   └── ai_classifier.py       # Local Ollama AI event parsing with human review & anti-hallucination
├── experiments/
│   ├── experiment_config.py   # Experiment configuration & metadata tracking
│   ├── refinement.py          # Multi-region cluster identification & recursive child experiments
│   ├── validation.py          # Held-out validation against empirical random baselines
│   └── reports.py             # Research report generation and text export
├── interface/
│   └── cli.py                 # Interactive and scripted command-line interface
├── tests/
│   ├── test_time_search.py    # Time calculations, IANA timezones, and candidate uniqueness
│   ├── test_chart_generator.py# Chart generation, D1/D9/D60/D10, and feature extraction
│   ├── test_database.py       # SQLite CRUD operations and JSON/CSV export
│   ├── test_event_rules_and_scoring.py # Rule matching, attribution, and transparent scoring
│   ├── test_refinement_and_validation.py # Refinement lineage, random baselines, and validation
│   ├── test_ai_classifier.py  # Local Ollama AI classification, date grounding, and human review
│   └── test_cli.py            # End-to-end CLI commands and interactive wizard
├── main.py                    # Root entrypoint
├── requirements.txt           # Python dependencies
└── README.md
```

---

## Phase Implementations

### Phase 1: Candidate Timestamp Generator
- **Timezone Parsing**: Full IANA timezone database resolution and UTC offset support.
- **Interval Spacing**: Deterministically places exactly 120 unique timestamps across the search interval ($t_i = t_{\text{start}} + i \cdot \frac{\Delta t}{119}$).
- **Endpoint Preservation**: Exact retention of interval endpoints without premature rounding.

### Phase 2: PyJHora & Swiss Ephemeris Engine
- **Chart Calculation**: Generates Rasi (D1), Navamsa (D9), Shashtyamsa (D60), and Dasamsa (D10).
- **Ayanamsa**: Calibrated with Lahiri Ayanamsa (`swe.SIDM_LAHIRI`).
- **Feature Extraction**: Whole-sign house positions (1-12), Parashari house rulerships, planetary conjunctions, and Parashari aspects (special aspects for Mars, Jupiter, Saturn, Rahu, and Ketu).

### Phase 3: SQLite Storage & Machine-Readable Export
- **Database (`data/research.db`)**: Normalized tables for `experiments`, `candidate_charts`, `events`, and `candidate_scores`.
- **Exporters**: Full JSON export and tabular CSV summaries with Lagna coordinates and scores.

### Phase 4: Life Events & Deterministic Scoring
- **Event Schema**: Life events categorized into Marriage, Childbirth, Career Change, Relocation, Education, Health / Illness, and Bereavement.
- **Training vs Held-Out Split**: Events flagged as `is_training=True` or `is_training=False` (held-out validation).
- **Explainable Scoring**: Transparent attribution showing matched rules, point contributions, and unevaluated events.

### Phase 5: Candidate Ranking & Multi-Region Refinement
- **Candidate Ranking**: Sorts 120 candidate times by score with attribution breakdowns.
- **Multi-Region Cluster Detection**: Identifies multiple local peaks and clusters rather than collapsing prematurely onto a single timestamp.
- **Refinement Lineage**: Creates child experiments with narrower intervals, recalculates 120 new charts, copies events, and tracks parent-child lineage in the database.

### Phase 6: Empirical Research Validation & Baselines
- **Held-Out Validation**: Evaluates the top candidate on held-out validation events unseen during training.
- **Random Candidate Baseline**: Simulates an empirical distribution of random candidate times across the interval to test statistical significance.
- **Empirical Verdict**: Honestly reports if the top candidate fails to outperform random noise. Never fabricates statistical significance.

### Phase 7: Local AI-Assisted Event Classification (Ollama)
- **Zero API Keys & High Privacy**: Connects to the local Ollama daemon (`http://127.0.0.1:11434`), ensuring 100% private, local execution.
- **Strict Human-in-the-Loop Review**: Every AI proposal requires explicit user approval (`[Y/n/edit]`) before saving to the database.
- **Deterministic Date Grounding**: If the original statement lacks an exact day (e.g. "winter 2022" or "in 2021"), Python checks flag `clarification_needed: true` to prevent the LLM from inventing or guessing dates.
- **Graceful Fallback**: Works seamlessly without an active model or API key via manual flag entry.

---

## CLI Commands

### 1. Interactive Experiment Wizard
```bash
python main.py interactive
```

### 2. Generate Candidate Times and Kundalis
```bash
python main.py generate \
  --subject-id "Subj-001" \
  --birthplace "Jaipur, Rajasthan, India" \
  --date 2003-05-14 \
  --start-time 21:00:00 \
  --end-time 22:00:00 \
  --timezone Asia/Kolkata \
  --lat 26.9124 \
  --lon 75.7873 \
  --calculate-charts \
  --save-db
```

### 3. Record Life Events

#### Broadened Event Categories:
The research engine supports 12 standardized life event categories, covering all major classical Vedic Bhavas (houses):

1. **`Education`**: School/college admission, graduation, board results (4th/5th house).
2. **`Career Change`**: New job, promotion, resignation, founding a venture (10th house).
3. **`Relocation`**: Moving home, university/job relocation, immigration (9th/12th house, Moon/Rahu).
4. **`Marriage`**: Wedding ceremony, legal marriage, engagement (7th house, Venus).
5. **`Relationship / Partnership`**: Romantic milestones, committed partnership, serious dating (5th/7th house, Venus).
6. **`Property / Asset / Financial`**: Major purchase/delivery (laptop, computer, vehicle, car, bike, property), financial windfalls (4th/2nd/11th house).
7. **`Exam / Competition / Challenge`**: Competitive exams, technical/job interviews, rejections, legal hurdles, rivalries (6th/10th/3rd house).
8. **`Health / Illness`**: Severe physical illness, burns, accidents, surgeries, hospitalizations (6th/8th house, D9/D60 Mars).
9. **`Bereavement`**: Passing of family members, elders, relatives (Maraka 2nd/7th/12th house, Saturn).
10. **`Recognition / Achievement`**: Awards, public recognition, honors, major milestones (10th/11th house, Sun/Jupiter).
11. **`Spiritual / Pilgrimage`**: Spiritual initiation, pilgrimage, meditation turning points (9th/12th house, Jupiter/Ketu).
12. **`Other`**: Any documented life milestone not covered above.

*Tip: Convenient aliases are accepted (e.g. `--type "relationship"`, `--type "laptop"`, `--type "interview"`, `--type "exam"`).*

#### Manual Entry:
```bash
# Add training event
python main.py add-event --experiment-id 1 --type "Education" --date "2021-07-15" --desc "High school graduation"

# Add asset / purchase event
python main.py add-event --experiment-id 1 --type "Property / Asset / Financial" --date "2023-10-17" --desc "First laptop delivery"

# Add competitive exam or interview event
python main.py add-event --experiment-id 1 --type "Exam / Competition / Challenge" --date "2024-05-10" --desc "Technical interview"

# Add held-out validation event
python main.py add-event --experiment-id 1 --type "Relocation" --date "2023-08-01" --desc "Moved to university" --validation
```

#### Local AI-Assisted Entry (Ollama):
```bash
# Automatically parse natural language statement and review interactively
python main.py add-event --experiment-id 1 --ai "I was promoted to Senior Engineering Manager at Bangalore on 2023-04-15"

# Specify a specific local model (default auto-detects e.g. lfm2.5:8b or bonsai-2:9b)
python main.py add-event --experiment-id 1 --ai "Got married in Goa on 2024-11-20" --model "lfm2.5:8b"

# Inspect and parse without saving:
python main.py classify-event "Completed Master's degree on 2022-06-15"
```

#### Managing, Editing & Deleting Events:
```bash
# 1. View all recorded events with their Event IDs:
python main.py list-events --experiment-id 1

# 2. Interactively edit an event (press Enter to keep current values):
python main.py edit-event --event-id 1

# Or edit specific fields directly via flags:
python main.py edit-event --event-id 1 --date 2021-03-08 --desc "Class 10th result declared"
python main.py edit-event --event-id 5 --type "Marriage" --training
python main.py edit-event --event-id 3 --weight 1.5 --validation

# 3. Delete an event:
python main.py delete-event --event-id 4

# 4. Delete an experiment (and all its candidate charts and scores):
python main.py delete-experiment --experiment-id 2
```

### 4. Score & Rank Candidates
```bash
python main.py score --experiment-id 1
python main.py rank --experiment-id 1 --top 10
```

### 5. Refine Candidate Region (Child Experiment)
```bash
python main.py refine --experiment-id 1 --start-time 21:00:00 --end-time 21:10:00
```

### 6. Run Empirical Validation
```bash
python main.py validate --experiment-id 1 --samples 50
```

### 7. View or Save Research Report
```bash
python main.py report --experiment-id 1 --output experiment_report.txt
```

### 8. Export to JSON or CSV
```bash
python main.py export --experiment-id 1 --format json --output exp_export.json
python main.py export --experiment-id 1 --format csv --output exp_export.csv
```

---

## Running Tests

Run the full suite of 67 unit and integration tests:
```bash
.venv/bin/pytest -v
```
