#!/usr/bin/env python3
from pathlib import Path
import argparse
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.validation import create_metadata_template

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--rows", type=int, default=30)
args = parser.parse_args()
create_metadata_template(args.output, args.rows)
print(args.output)
