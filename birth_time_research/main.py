"""Main entrypoint for Birth Time Research system."""

import sys
from pathlib import Path

# Ensure root workspace directory is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from birth_time_research.interface.cli import main

if __name__ == "__main__":
    sys.exit(main())
