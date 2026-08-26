#!/usr/bin/env python3
"""Materialize one retained model-IR bundle into a regenerable snapshot."""

from __future__ import annotations

import argparse
from pathlib import Path

from wa_hls4ml_ingest.pipeline.model_ir import materialize_model_ir


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("project", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(materialize_model_ir(args.project, args.destination))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
