"""Run the maintained scraper with the current working directory as output root."""
import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    project = Path(__file__).resolve().parent / "proyek_mining"
    sys.path.insert(0, str(project))
    runpy.run_path(str(project / "scrappingdata.py"), run_name="__main__")
