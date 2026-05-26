#!/usr/bin/env python3
"""Compatibility entry point for baseline runs."""

from __future__ import annotations

import subprocess
import sys


if __name__ == "__main__":
    subprocess.run([sys.executable, "method/run_experiments.py", *sys.argv[1:]], check=True)
