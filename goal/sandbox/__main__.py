"""Entry point for `python3 -m goal.sandbox`."""
from __future__ import annotations

import sys

from goal.sandbox.cli import main

if __name__ == "__main__":
    sys.exit(main())
