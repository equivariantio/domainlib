"""Generic console state and delivery without model or source execution."""

import sys
import logging
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from domainlib.console import ProgressDisplay
from domainlib.console.tasks import TaskView
from domainlib.console.streams import MessageStream, forward_output
from domainlib.console.messages import (
    OutputLine,
    OutputBuffer,
    MAX_LINE_LENGTH,
)
from domainlib.console.transport import Mailbox


def test_mailbox_coalesces_snapshots_and_preserves_final_state():
    mailbox = Mailbox()
    for step in range(100):
        mailbox.update({"completed": step})
    mailbox.message("finished")
    mailbox.close({"completed": 100}, interrupted=False)
    packet = mailbox.receive()
    assert packet["state"] == {"completed": 100}
    assert packet["messages"] == ["finished"]
    assert packet["close"]


def test_received_close_packet_keeps_its_messages():
    mailbox = Mailbox()
    mailbox.put(
        {
            "state": {"completed": 3},
            "messages": ["last message"],
            "close": True,
            "interrupted": True,
        }
    )
    packet = mailbox.receive()
    assert packet["messages"] == ["last message"]
    assert packet["state"]["completed"] == 3
    assert packet["interrupted"]


def test_mailbox_bounds_log_backlog_and_times_out_when_empty():
    mailbox = Mailbox()
    assert mailbox.receive(timeout=0) is None
    for i in range(110):
        mailbox.message(str(i))
    packet = mailbox.receive()
    assert packet["messages"][0] == "10 console messages omitted"
    assert packet["messages"][1] == "10"
    assert len(packet["messages"]) == 101


def test_task_snapshots_are_independent_and_keep_progress():
    console = Console(file=StringIO(), width=90)
    display = ProgressDisplay(console=console, enabled=False)
    with display:
        with display.phase("Requests", total=2, unit="requests") as task:
            display.advance(task)
            snapshot = display.view.snapshot()
            display.advance(task)
    assert snapshot["tasks"][0]["completed"] == 1
    assert display.view.tasks[task].completed == 2
    restored = TaskView(console=console)
    restored.restore(display.view.snapshot())
    assert restored.tasks[task].status == "done"
    assert restored.tasks[task].elapsed is not None


@pytest.mark.parametrize(
    "total, expected", [(None, 1), (0, 0), (1, 1), (53, 53)]
)
def test_task_dots_represent_individual_items_and_wrap(total, expected):
    console = Console(file=StringIO(), width=90)
    display = ProgressDisplay(console=console, enabled=False)
    with display, display.phase("Loading", total=total) as name:
        bar = display.view._bar(display.view.tasks[name], 8)
        assert bar.plain.count(".") == expected
        assert all(len(line) <= 8 for line in bar.plain.splitlines())
        if total:
            display.advance(name)
            bar = display.view._bar(display.view.tasks[name], 8)
            assert bar.plain.count(".") == expected
            assert bar.get_style_at_offset(console, 0).color.name == "green"
            assert display.view.tasks[name].completed == 1


def test_phase_failure_is_reported_and_propagated():
    display = ProgressDisplay(enabled=False)
    with pytest.raises(ValueError, match="source failure"), display:
        with display.phase("Requests") as task:
            raise ValueError("source failure")
    assert display.view.tasks[task].status == "failed"
    assert not display.session.active


def test_python_output_and_existing_log_handlers_are_restored():
    messages = []
    handler = logging.StreamHandler()
    original = handler.stream
    logger = logging.getLogger("domainlib.console.test")
    propagate, logger.propagate = logger.propagate, False
    logger.addHandler(handler)
    try:
        with forward_output(messages.append):
            print("ordinary output")
            logger.warning("logged output")
        assert handler.stream is original
    finally:
        logger.removeHandler(handler)
        logger.propagate = propagate
    assert [line.text for line in messages] == [
        "ordinary output",
        "logged output",
    ]
    assert all(line.complete for line in messages)


def test_partial_flush_is_deduplicated_and_newline_commits_the_row():
    messages = []
    output = OutputBuffer()

    def publish(line):
        messages.append(line)
        output.append(line)

    stream = MessageStream(StringIO(), publish)
    stream.write("par")
    stream.write("tial\nlast")
    stream.flush()
    stream.flush()
    assert [(line.text, line.complete) for line in messages] == [
        ("partial", True),
        ("last", False),
    ]

    stream.write(" line\n")
    stream.finish()
    assert [(line.text, line.complete) for line in output.lines] == [
        ("partial", True),
        ("last line", True),
    ]
    stream.write("x" * (MAX_LINE_LENGTH + 1))
    assert len(stream.buffer) == MAX_LINE_LENGTH


def test_output_tail_bounds_multiline_messages_and_visible_width():
    output = OutputBuffer(limit=2)
    output.append("old\nwarning\n" + "x" * 100)
    assert [line.text for line in output.lines] == ["warning", "x" * 100]
    stream = StringIO()
    Console(file=stream, width=20, force_terminal=False).print(output.render())
    assert "old" not in stream.getvalue()
    assert "warning" in stream.getvalue()
    assert (
        len(stream.getvalue().splitlines()) == 4
    )  # heading, two rows, spacer
    assert all(len(line) <= 20 for line in stream.getvalue().splitlines())


def test_carriage_returns_update_each_interleaved_stream_independently():
    output = OutputBuffer(limit=3)
    first = MessageStream(StringIO(), output.append)
    second = MessageStream(StringIO(), output.append)
    first.write("\rfirst 10%")
    first.flush()
    second.write("\rsecond 20%")
    second.flush()
    output.append("warning")
    first.write("\rfirst 90%")
    first.flush()
    assert [line.text for line in output.lines] == [
        "first 90%",
        "second 20%",
        "warning",
    ]
    first.write("\rfirst 100%\r")
    first.write(
        "\n"
    )  # CRLF commits the existing content rather than erasing it
    first.finish()
    assert output.lines[0].text == "first 100%"
    assert output.lines[0].complete
    first.write("next line\n")
    assert [line.text for line in output.lines] == [
        "second 20%",
        "warning",
        "next line",
    ]


def test_mailbox_coalesces_replaceable_output_without_losing_other_sources():
    import pickle

    mailbox = Mailbox()
    mailbox.message(OutputLine("10%", "first", False))
    mailbox.message(OutputLine("20%", "second", False))
    for i in range(200):
        mailbox.message(OutputLine(f"{i}%", "first", False))
    mailbox.message(OutputLine("done", "first"))
    packet = pickle.loads(pickle.dumps(mailbox.receive()))
    assert packet["messages"] == [
        OutputLine("done", "first"),
        OutputLine("20%", "second", False),
    ]


def test_inline_output_is_bounded_and_streams_restore_after_failure():
    console = Console(file=StringIO(), width=60, force_terminal=True)
    progress = ProgressDisplay(console=console, mode="inline", preview=2)
    original = sys.stdout, sys.stderr
    with pytest.raises(ValueError, match="failure"), progress:
        for text in ("first", "second", "last"):
            print(text)
        assert [row.text for row in progress.session.messages.lines] == [
            "second",
            "last",
        ]
        with forward_output(progress.message):
            print("nested output")
        assert progress.session.messages.lines[-1].text == "nested output"
        raise ValueError("failure")
    assert (sys.stdout, sys.stderr) == original
    assert not progress.session.active


@pytest.mark.parametrize("enabled", [False, True])
def test_plain_progress_announces_active_phases(enabled):
    stream = StringIO()
    progress = ProgressDisplay(
        title="Post-processing",
        console=Console(file=stream, width=90),
        mode="plain",
        enabled=enabled,
    )
    original = sys.stdout, sys.stderr
    with progress:
        assert (sys.stdout, sys.stderr) == original
        with progress.phase("Loading results", total=2, unit="runs") as task:
            progress.message("first batch ready")
            if enabled:
                assert "Post-processing: Loading results" in stream.getvalue()
                assert "first batch ready" in stream.getvalue()
                assert "completed" not in stream.getvalue()
            progress.advance(task, 2)

    if enabled:
        assert "Post-processing completed" in stream.getvalue()
        assert "2 / 2 runs" in stream.getvalue()
    else:
        assert stream.getvalue() == ""


def test_inline_live_frames_do_not_feed_back_into_output(monkeypatch):
    terminal = StringIO()
    monkeypatch.setattr(sys, "stdout", terminal)
    console = Console(width=60, force_terminal=True)
    with ProgressDisplay(
        console=console, mode="inline", preview=2
    ) as progress:
        print("external line", flush=True)
        progress.session.live.refresh()
        assert [row.text for row in progress.session.messages.lines] == [
            "external line"
        ]
    assert sys.stdout is terminal


def test_isolated_renderer_receives_final_progress_and_pending_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    log = tmp_path / "display.txt"
    with log.open("w", encoding="utf-8") as terminal:
        progress = ProgressDisplay(
            title="Domain sample",
            mode="live",
            isolated=True,
            width=90,
            console=Console(file=terminal, width=90),
        )
        with progress:
            transport = progress.session.process
            assert transport is not None
            with progress.phase("Collecting", total=2, unit="records") as task:
                print("producer finished", end="")
                progress.advance(task, 2)

        assert transport.error is None
        assert transport.process.poll() == 0

    output = log.read_text(encoding="utf-8")
    assert "Domain sample completed" in output
    assert "2 / 2 records" in output
    assert "producer finished" in output
