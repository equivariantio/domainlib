"""Generic console state and delivery without model or source execution."""

import logging
from io import StringIO

import pytest
from rich.console import Console

from domainlib.console import ProgressDisplay
from domainlib.console.tasks import TaskView
from domainlib.console.streams import MessageStream, forward_output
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
    assert messages == ["ordinary output", "logged output"]


def test_partial_output_flush_does_not_duplicate_lines():
    messages = []
    stream = MessageStream(StringIO(), messages.append)
    stream.write("par")
    stream.write("tial\nlast")
    stream.flush()
    stream.flush()
    assert messages == ["partial", "last"]
