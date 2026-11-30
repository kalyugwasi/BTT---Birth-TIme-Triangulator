import sys
from pathlib import Path
import pytest

# Add project root to sys.path
root_dir = Path(__file__).resolve().parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))


@pytest.fixture(autouse=True)
def isolate_test_database(tmp_path, monkeypatch):
    """Ensure all tests operate on an isolated temporary database, keeping production data clean."""
    test_db = tmp_path / "pytest_isolated.db"
    monkeypatch.setattr("birth_time_research.data.db.DEFAULT_DB_PATH", test_db)
    monkeypatch.setattr("birth_time_research.interface.cli.DEFAULT_DB_PATH", test_db)

