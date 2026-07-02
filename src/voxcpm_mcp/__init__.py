"""VoxCPM-0.5B MCP server."""

__all__ = ["main"]


def main() -> None:
    from .server import main as _main

    _main()
