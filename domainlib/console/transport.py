"""Bounded snapshot delivery to an isolated renderer."""

import sys
import contextlib
import subprocess
from queue import Empty, Queue
from typing import Any, BinaryIO, overload
from threading import Thread, Condition
from collections import deque

from domainlib.console.view import ConsoleView
from domainlib.console.messages import OutputLine
from domainlib.console.protocol import send, receive


class Mailbox:
    """Manager class for console messages."""

    def __init__(self) -> None:
        self.condition = Condition()
        self.state = None
        self.messages = deque(maxlen=100)
        self.omitted = 0
        self.closing = False
        self.interrupted = False

    def update(self, state: dict[str, Any] | None) -> None:
        with self.condition:
            self.state = state
            self.condition.notify()

    def message(self, text: str | OutputLine) -> None:
        with self.condition:
            self._append(text)
            self.condition.notify()

    def _append(self, text: str | OutputLine) -> None:
        if isinstance(text, OutputLine) and text.source:
            for index in range(len(self.messages) - 1, -1, -1):
                previous = self.messages[index]
                if (
                    isinstance(previous, OutputLine)
                    and previous.source == text.source
                ):
                    if not previous.complete:
                        self.messages[index] = text
                        return
                    break

        if len(self.messages) == self.messages.maxlen:
            self.omitted += 1

        self.messages.append(text)

    def close(self, state: dict[str, Any] | None, interrupted: bool) -> None:
        with self.condition:
            if state is not None:
                self.state = state

            self.closing = True
            self.interrupted = interrupted
            self.condition.notify()

    def put(self, packet: dict[str, Any]) -> None:
        """Apply a received packet before waking the renderer."""
        with self.condition:
            if packet["state"] is not None:
                self.state = packet["state"]

            for message in packet["messages"]:
                self._append(message)

            if packet["close"]:
                self.closing = True
                self.interrupted = packet["interrupted"]

            self.condition.notify()

    @overload
    def receive(self, timeout: None = None) -> dict[str, Any]: ...

    @overload
    def receive(self, timeout: float | None) -> dict[str, Any] | None: ...

    def receive(self, timeout: float | None = None) -> dict[str, Any] | None:
        with self.condition:
            if not self.condition.wait_for(self._available, timeout=timeout):
                return None

            messages = list(self.messages)
            if self.omitted:
                messages.insert(0, f"{self.omitted} console messages omitted")

            packet = {
                "state": self.state,
                "messages": messages,
                "close": self.closing,
                "interrupted": self.interrupted,
            }
            self.state = None
            self.messages.clear()
            self.omitted = 0

            return packet

    def _available(self) -> bool:
        return self.state is not None or bool(self.messages) or self.closing


class ProcessDisplay:
    """A renderer process with a non-blocking message mailbox."""

    def __init__(
        self, view: ConsoleView, width: int | None, refresh_per_second: float
    ) -> None:
        self.mailbox = Mailbox()
        self.responses = Queue()
        self.error = None
        self.sender = None
        self.reader = None
        self.process = None
        self.terminal = view.console.file
        view_path = f"{type(view).__module__}:{type(view).__qualname__}"
        self.initial = {
            "view": view_path,
            "options": view.options(),
            "state": view.snapshot(),
            "width": width,
            "refresh_per_second": refresh_per_second,
        }

    def start(self) -> None:
        try:
            self.process = subprocess.Popen(
                [sys.executable, "-m", "domainlib.console.worker"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.terminal,
            )
            self.reader = Thread(target=self._read_responses, daemon=True)
            self.sender = Thread(target=self._send, daemon=True)
            self.reader.start()
            self.sender.start()
            self._response("ready", timeout=15)
        except BaseException:
            self.dispose()
            raise

    def publish(self, state: dict[str, Any]) -> None:
        self.mailbox.update(state)

    def message(self, text: str | OutputLine) -> None:
        self.mailbox.message(text)

    def _send(self) -> None:
        try:
            send(self.process.stdin, self.initial)
            self._send_pending()
        except Exception as error:
            kind = type(error).__name__
            self.error = f"Console delivery failed ({kind}): {error}"
            self.responses.put({"error": self.error})

    def _send_pending(self) -> None:
        while True:
            packet = self.mailbox.receive()
            send(self.process.stdin, packet)
            if packet["close"]:
                return

    def _read_responses(self) -> None:
        try:
            while True:
                response = receive(self.process.stdout)
                self.responses.put(response)
                if response.get("status") == "closed" or "error" in response:
                    return
        except Exception as error:
            message = f"Console renderer exited: {error}"
            self.responses.put({"error": message})

    def close(self, state: dict[str, Any] | None, interrupted: bool) -> None:
        self.mailbox.close(state, interrupted)
        try:
            if self.sender is not None:
                self.sender.join(timeout=5)
            self._response("closed", timeout=5)
        except (RuntimeError, EOFError, OSError) as error:
            self.error = self.error or str(error) or "Console renderer exited"
        finally:
            self.dispose()

    def _response(self, expected: str, timeout: float) -> None:
        try:
            response = self.responses.get(timeout=timeout)
        except Empty:
            raise RuntimeError(
                f"Console renderer did not respond: {expected}"
            ) from Empty

        if response.get("status") != expected:
            raise RuntimeError(
                response.get("error", "Console renderer failed")
            )

    def dispose(self) -> None:
        self.mailbox.close(None, interrupted=True)
        if self.process is None:
            return

        if not self._wait(timeout=1):
            self.process.terminate()
            if not self._wait(timeout=2):
                self.process.kill()
                self.process.wait(timeout=2)

        self._close_stream(self.process.stdin)
        self._close_stream(self.process.stdout)
        if self.sender is not None and self.sender.ident is not None:
            self.sender.join(timeout=1)
        if self.reader is not None and self.reader.ident is not None:
            self.reader.join(timeout=1)

    def _wait(self, timeout: float) -> bool:
        try:
            self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return False
        return True

    @staticmethod
    def _close_stream(stream: BinaryIO) -> None:
        with contextlib.suppress(OSError):
            stream.close()
