"""Запуск из корня проекта: python scripts/training/train.py --epochs 30"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from echo_ai.train import main

if __name__ == "__main__":
    main()
