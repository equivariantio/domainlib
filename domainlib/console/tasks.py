"""Generic task progress for sampling, preparation, and artifact generation."""

from time import monotonic
from typing import Any, Self
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from collections.abc import Iterator

from rich.text import Text
from rich.table import Table
from rich.console import Group, Console

from domainlib.console.view import ConsoleView
from domainlib.console.layout import dots, timer, queue_block, preview_rows
from domainlib.console.session import ConsoleSession
from domainlib.console.messages import OutputLine


@dataclass
class ProgressTask:
    """Presentation state for units of work measuring task progress."""

    name: str
    label: str
    total: int | None = None
    unit: str = "items"
    parent: str | None = None
    status: str = "queued"
    completed: int = 0
    detail: str = ""
    started: float | None = None
    elapsed: float | None = None


class TaskView(ConsoleView):
    """Render a task queue with counts, details, and elapsed times."""

    def __init__(
        self,
        *,
        title: str = "Progress",
        preview: int = 7,
        refresh_per_second: float = 10,
        console: Console | None = None,
    ) -> None:
        self.console = console or Console()
        self.title, self.preview = title, preview
        self.refresh_per_second = refresh_per_second
        self.tasks: dict[str, ProgressTask] = {}
        self.started = monotonic()
        self.elapsed = None
        self.frame = 0

    def options(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "preview": self.preview,
            "refresh_per_second": self.refresh_per_second,
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "tasks": [asdict(task) for task in self.tasks.values()],
            "started": self.started,
            "elapsed": self.elapsed,
        }

    def restore(self, state: dict[str, Any]) -> None:
        tasks = [ProgressTask(**value) for value in state["tasks"]]
        self.tasks = {task.name: task for task in tasks}
        self.started, self.elapsed = state["started"], state["elapsed"]

    def _style(self) -> str:
        half = max(1, round(self.refresh_per_second * 0.6))
        return "bold" if self.frame % (2 * half) >= half else "dim"

    def _bar(self, task: ProgressTask, width: int) -> Text:
        if task.total is None:
            return dots([task.status], width, self._style())

        filled = min(task.total, task.completed)
        states = ["done"] * filled + ["queued"] * (task.total - filled)
        if task.status in {"running", "failed"} and filled < task.total:
            states[filled] = task.status

        return dots(states, width, self._style())

    def _counter(self, task: ProgressTask) -> str:
        if task.total is None and not task.completed:
            return task.status

        count = str(task.completed)
        if task.total is not None:
            count += f" / {task.total}"

        return f"{count} {task.unit}"

    def _label(self, task: ProgressTask) -> str:
        depth, parent = 0, task.parent
        while parent is not None:
            depth += 1
            parent = self.tasks[parent].parent

        return "  " * depth + task.label

    def _add_row(
        self, table: Table, task: ProgressTask, bar_width: int, final: bool
    ) -> None:
        elapsed = task.elapsed
        if task.started is not None:
            elapsed = monotonic() - task.started

        detail = self._counter(task)
        if task.detail and not final:
            detail += f" · {task.detail}"

        style = "dim italic" if task.status in {"done", "failed"} else None
        table.add_row(
            Text(self._label(task)),
            self._bar(task, bar_width),
            Text(detail),
            timer(elapsed, task.status == "running"),
            style=style,
        )

    def _table(self, *, final: bool = False) -> Group:
        rows = [(name, task.status) for name, task in self.tasks.items()]
        selected = rows if final else preview_rows(rows, self.preview)
        width = self.console.width
        label_width = min(32, max(6, width // 3))
        bar_width = min(24, max(1, width - label_width - 37))
        table = Table(box=None, expand=False)
        table.add_column("Tasks", width=label_width, no_wrap=True)
        table.add_column("", width=bar_width)
        table.add_column("", max_width=30)
        table.add_column("", width=9, justify="right", no_wrap=True)
        for name, _ in selected:
            self._add_row(table, self.tasks[name], bar_width, final)

        visible = {name for name, _ in selected}
        return queue_block(self.console, table, rows, visible, "tasks")

    def render(self) -> Group:
        self.frame += 1
        elapsed = self.elapsed
        if elapsed is None:
            elapsed = monotonic() - self.started

        heading = Text(self.title, style="bold")
        heading.append(" · ")
        heading.append_text(timer(elapsed, self.elapsed is None))

        return Group(heading, Text(""), self._table())

    def report(self, interrupted: bool = False) -> None:
        status = "interrupted" if interrupted else "completed"
        self.console.print(Text(f"{self.title} {status}"))
        self.console.print(self._table(final=True))


class ProgressDisplay:
    """Publish task progress through a shared session."""

    def __init__(
        self,
        *,
        title: str = "Progress",
        mode: str = "auto",
        enabled: bool = True,
        preview: int = 7,
        width: int | None = None,
        refresh_per_second: float = 10,
        console: Console | None = None,
        isolated: bool | None = None,
    ) -> None:
        if preview < 1 or (width is not None and width < 20):
            raise ValueError("Invalid console dimensions")
        use_process = console is None if isolated is None else isolated
        self.view = TaskView(
            title=title,
            preview=preview,
            console=console or Console(width=width),
            refresh_per_second=refresh_per_second,
        )
        self.session = ConsoleSession(
            self.view,
            mode=mode,
            enabled=enabled,
            isolated=use_process,
            width=width,
            refresh_per_second=refresh_per_second,
        )

    def __enter__(self) -> Self:
        self.view.started = monotonic()
        self.view.elapsed = None
        self.view.frame = 0
        self.session.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.view.elapsed = monotonic() - self.view.started
        for task in self.view.tasks.values():
            if task.status == "running":
                self._stop(task, "failed" if exc[0] else "done")
        self.session.close(interrupted=exc[0] is not None)

    def add_task(
        self,
        label: str,
        *,
        total: int | None = None,
        unit: str = "items",
        parent: str | None = None,
    ) -> str:
        if total is not None and total < 0:
            raise ValueError("Task totals must be nonnegative")
        if parent is not None and parent not in self.view.tasks:
            raise ValueError("Parent task must already exist")

        name = f"task-{len(self.view.tasks)}"
        self.view.tasks[name] = ProgressTask(name, label, total, unit, parent)
        self.session.publish(force=True)

        return name

    def start(self, name: str) -> None:
        task = self.view.tasks[name]
        task.status, task.started = "running", monotonic()
        self.session.publish(force=True)
        if not self.session.interactive:
            self.session.message(f"{self.view.title}: {task.label}")

    def detail(self, name: str, text: str) -> None:
        self.view.tasks[name].detail = text
        self.session.publish(force=True)

    def advance(self, name: str, amount: int = 1) -> None:
        if amount < 0:
            raise ValueError("Progress increments must be nonnegative")

        self.view.tasks[name].completed += amount
        self.session.publish()

    def _stop(self, task: ProgressTask, status: str) -> None:
        if task.started is not None:
            task.elapsed = monotonic() - task.started
            task.started = None
        task.status = status

    def finish(self, name: str, *, failed: bool = False) -> None:
        task = self.view.tasks[name]
        self._stop(task, "failed" if failed else "done")
        self.session.publish(force=True)

    def message(self, text: str | OutputLine) -> None:
        self.session.message(text)

    @contextmanager
    def phase(
        self,
        label: str,
        *,
        total: int | None = None,
        unit: str = "items",
        parent: str | None = None,
    ) -> Iterator[str]:
        """Report success or failure around a bounded unit of work."""
        name = self.add_task(label, total=total, unit=unit, parent=parent)
        self.start(name)

        try:
            yield name
        except BaseException:
            self.finish(name, failed=True)
            raise
        else:
            self.finish(name)
