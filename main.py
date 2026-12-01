"""Entry point: run with `uv run main.py`.

All settings live in the constants below; no command line arguments needed.
"""

from pathlib import Path

from src.data_loader import load_data, save_cleaning_report

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
DATA_DIR = Path("data")
OUTPUT_DIR = Path("output")


def main() -> None:
    data = load_data(DATA_DIR)

    save_cleaning_report(data, OUTPUT_DIR / "cleaning")


if __name__ == "__main__":
    main()
