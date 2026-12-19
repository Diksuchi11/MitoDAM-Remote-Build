"""Allow `python -m mitodam.recovery` execution."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
