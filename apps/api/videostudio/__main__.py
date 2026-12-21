"""Run videostudio from the console script or python -m videostudio."""

from videostudio.cli import main as main

if __name__ == "__main__":
    raise SystemExit(main())
