"""Buffer mechanisms for handling external-output lines/messages."""

from threading import RLock
from collections import deque
from dataclasses import dataclass

from rich.text import Text
from rich.console import Group

MAX_LINE_LENGTH = 8192


@dataclass(frozen=True)
class OutputLine:
    """Captured external metadata for a stream line."""

    text: str
    source: str
    complete: bool = True


class OutputBuffer:
    """Retain a small tail of output, with one pending line per stream.

    Note that incomplete lines from a stream source are replaced by that
    source's row.
    """

    def __init__(self, limit: int = 7) -> None:
        if limit < 1:
            raise ValueError("Output line limit must be positive")

        self.lines: deque[OutputLine] = deque(maxlen=limit)
        self.lock = RLock()

    def append(self, message: str | OutputLine) -> None:
        if isinstance(message, str):
            for line in message.splitlines() or [""]:
                self.append(OutputLine(line, ""))
            return

        row = OutputLine(
            message.text[-MAX_LINE_LENGTH:], message.source, message.complete
        )
        with self.lock:
            if row.source:
                for index, previous in enumerate(self.lines):
                    if previous.source == row.source and not previous.complete:
                        self.lines[index] = row
                        return

            self.lines.append(row)

    def render(self) -> Group:
        """Render entries and limit to one terminal row to bound wrapping."""
        with self.lock:
            lines = tuple(self.lines)

        if not lines:
            return Group()

        rendered = []
        for row in lines:
            text = Text.from_ansi(row.text)
            text.no_wrap, text.overflow = True, "ellipsis"
            rendered.append(text)

        return Group(Text("Recent output", style="dim"), *rendered, Text(""))
