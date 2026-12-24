"""An MCP server, so an AI assistant can ask the same three questions: flood-radar-mcp"""

from __future__ import annotations

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
except ModuleNotFoundError as e:
    raise SystemExit('The MCP server needs one more package. Run: python -m pip install "flood-radar-england[mcp] @ git+https://github.com/air-and-flood-consultants/flood-radar-england"') from e

from . import __version__, tool

server = MCPServer(
    "flood-radar-england",
    version=__version__,
    instructions="Maps open flood water in England from satellite radar on a given date and checks it against the Environment Agency's open records. Radar misses water between "
    "buildings and under trees, so never say a place was not flooded because the map is empty. Always say when the satellite passed, how good the map is, and any warning about the season, the coast or land that is often wet. Never guess a postcode or a date.",
)


def _ask(question, *args) -> dict:
    """Pass the reason on, so the assistant can put it right instead of guessing."""
    try:
        return question(*args)
    except tool.NotFound as e:
        raise ToolError(str(e)) from e
    except OSError as e:
        raise ToolError("One of the open data services did not answer. Try again in a few minutes.") from e


@server.tool()
def radar_passes(where: str, start: str, end: str) -> dict:
    """When satellite radar looked at an English postcode or 'latitude longitude' between two dates like 2024-01-03. Use it to pick the pass closest to a flood's peak."""
    return _ask(tool.radar_passes, where, start, end)


@server.tool()
def flood_map(where: str, date: str, km: float = 10, orbit: int | None = None, save_folder: str | None = None) -> dict:
    """Open flood water around an English postcode or 'latitude longitude' on the radar pass closest to a date: area, main roads, nearby residents, and how much is in the official flood record. Takes 10 to 60 seconds. save_folder writes a web map, GeoJSON and GeoTIFF."""
    return _ask(tool.flood_map, where, date, km, orbit, save_folder)


@server.tool()
def how_good_is_it() -> dict:
    """How well the map and simpler methods did on floods they had not seen."""
    return tool.how_good()


def main():
    server.run()


if __name__ == "__main__":
    main()
