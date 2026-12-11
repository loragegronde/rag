"""Entry point for ``uv run python -m src``."""

import fire

from .cli import Cli


def main() -> None:
    """Dispatch CLI commands through Python Fire."""
    fire.Fire(Cli)


if __name__ == "__main__":
    main()
