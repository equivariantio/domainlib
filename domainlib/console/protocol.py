"""Local-process messages."""

import pickle
from typing import Any, BinaryIO


def send(stream: BinaryIO, packet: object) -> None:
    """Write one packet to the provided binary pipe."""
    pickle.dump(packet, stream, protocol=pickle.HIGHEST_PROTOCOL)
    stream.flush()


def receive(stream: BinaryIO) -> Any:
    """Read one packet from the provided binary pipe."""
    return pickle.load(stream)
