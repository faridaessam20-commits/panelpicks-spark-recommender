"""Run the PanelPicks pipeline end to end.

    python scripts/download_data.py      # once: fetch the raw Goodreads files
    python run_pipeline.py all           # ingest -> clean -> eda -> split -> train/evaluate
    python run_pipeline.py perf          # performance & scalability experiments
    streamlit run dashboard/app.py       # dashboard
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from panelpicks.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
