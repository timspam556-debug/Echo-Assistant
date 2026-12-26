"""Запуск рабочей панели Echo AI из IDE или терминала."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from echo_ai.gui.window import run

if __name__ == "__main__":
    run(Path(__file__).resolve().parent)
