"""Shared queue selection and terminal formatting."""

from collections import Counter
from collections.abc import Sequence

from rich.rule import Rule
from rich.text import Text
from rich.table import Table
from rich.console import Group, Console
from rich.constrain import Constrain


def preview_rows(rows: Sequence[tuple[str, str]], size: int):
    """Center active items and borrow spare slots from either side."""
    active, completed, queued = [], [], []
    for row in rows:
        if row[1] == "running":
            active.append(row)
        elif row[1] == "queued":
            queued.append(row)
        else:
            completed.append(row)

    room = max(0, size - len(active))
    above = min(len(completed), room // 2)
    below = min(len(queued), room - above)
    above = min(len(completed), room - below)
    previous = completed[-above:] if above else []

    return previous + active + queued[:below]


def timer(seconds: float | None, active: bool) -> Text:
    """Format elapsed time into a compact human-readable format."""
    if seconds is None:
        return Text("—", style="dim")

    hours, remainder = divmod(max(0, int(seconds)), 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        label = f"{hours}h" + (f" {minutes}m" if minutes else "")
    elif minutes:
        label = f"{minutes}m" + (f" {secs}s" if secs else "")
    else:
        label = f"{secs}s"

    return Text(label, style="" if active else "dim")


def dots(states: Sequence[str], width: int, active_style: str) -> Text:
    """Status dots with a simple progress animation phase."""
    styles = {
        "done": "green",
        "failed": "red",
        "queued": "dim",
        "running": active_style,
    }

    result = Text()
    for i, state in enumerate(states):
        if i and i % width == 0:
            result.append("\n")
        result.append(".", style=styles[state])

    return result


def queue_block(console: Console, table: Table, rows, visible, noun: str):
    """Positon completed items above and pending items below status queues."""
    hidden = Counter(status for name, status in rows if name not in visible)
    completed = hidden["done"] + hidden["failed"]
    heading = table.columns[0].header
    table.show_header = False
    width = console.measure(table).maximum

    parts = [Text(f" {heading}", style="bold")]
    if completed:
        parts.append(queue_notice(f"{completed} completed {noun}", width))

    parts.append(table)
    if hidden["queued"]:
        parts.append(queue_notice(f"{hidden['queued']} pending {noun}", width))

    return Group(*parts)


def queue_notice(label: str, width: int) -> Constrain:
    """Center a dim divider across the queue's measured width."""
    rule = Rule(Text(label, style="dim italic"), style="dim")
    return Constrain(rule, width=width)
