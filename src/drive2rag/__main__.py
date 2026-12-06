"""Allow `python -m drive2rag` to behave like the console script."""

from drive2rag.cli import main

if __name__ == "__main__":  # pragma: no cover - trivial entry point
    main()
