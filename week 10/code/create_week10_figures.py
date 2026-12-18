#!/usr/bin/env python3
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE))
from src.week10_plots import create_all

if __name__ == "__main__":
    for path in create_all(ROOT/'week 10' / 'visualizations'):
        print(f"Created {path}")
