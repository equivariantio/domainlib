"""Queue selection and terminal formatting."""

from collections import Counter
from collections.abc import Mapping, Iterable, Sequence

from rich.rule import Rule
from rich.text import Text
from rich.table import Table
from rich.console import Group, Console
from rich.constrain import Constrain


def preview_rows(
    rows: Sequence[tuple[str, str]],
    size: int,
    *,
    completed_order: Mapping[str, tuple[float, float]] | None = None,
) -> list[tuple[str, str]]:
    """Create preview layout, centering active items."""
    active, completed, queued = [], [], []
    for row in rows:
        if row[1] == "running":
            active.append(row)
        elif row[1] == "queued":
            queued.append(row)
        else:
            completed.append(row)

    if completed_order is not None:
        completed.sort(key=lambda row: completed_order.get(row[0], (0.0, 0.0)))

    active = active[:size]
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
        "interrupted": "red",
        "queued": "dim",
        "running": active_style,
    }

    result = Text()
    for i, state in enumerate(states):
        if i and i % width == 0:
            result.append("\n")
        result.append(".", style=styles[state])

    return result


def queue_block(
    console: Console,
    table: Table,
    rows: Iterable[tuple[str, str]],
    visible: Iterable[str],
    noun: str,
    *,
    heading: Text | None = None,
) -> Group:
    """Lay out completed and pending items around a queue table."""
    visible = set(visible)
    hidden = Counter(status for name, status in rows if name not in visible)
    completed = hidden["done"] + hidden["failed"] + hidden["interrupted"]
    pending = hidden["queued"]
    active = hidden["running"]
    above = f"{completed} completed {noun}" if completed else ""
    below = f"{pending} pending {noun}" if pending else ""
    middle = f"{active} other active {noun}" if active else ""

    if heading is None:
        heading = Text(f" {table.columns[0].header}", style="bold")
        table.show_header = False

    if above or middle or below:
        # leave room for a space and a rule character on either side
        notice_width = max(len(above), len(middle), len(below)) + 4
        notice_width = min(console.width, notice_width)
        table.min_width = max(table.min_width or 0, notice_width)

    width = console.measure(table).maximum
    parts = [Constrain(heading, width=width)]

    if above:
        parts.append(queue_notice(above, width))
    if middle:
        parts.append(queue_notice(middle, width))

    parts.append(table)
    if below:
        parts.append(queue_notice(below, width))

    return Group(*parts)


def queue_notice(label: str, width: int) -> Constrain:
    """Center a dim divider across the queue's measured width."""
    rule = Rule(Text(label, style="dim italic"), style="dim")
    return Constrain(rule, width=width)
