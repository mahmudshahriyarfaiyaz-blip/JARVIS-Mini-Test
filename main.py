"""JARVIS Mini — application entry point."""

import sys


def main() -> int:
    try:
        import tkinter  # noqa: F401
    except ImportError:
        print("Tkinter is required. On Windows it ships with the official Python installer.")
        return 2
    from gui import launch
    launch()
    return 0


if __name__ == "__main__":
    sys.exit(main())