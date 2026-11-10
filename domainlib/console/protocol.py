"""Local-process messages."""

import pickle


def send(stream, packet) -> None:
    """Write one packet to the provided binary pipe."""
    pickle.dump(packet, stream, protocol=pickle.HIGHEST_PROTOCOL)
    stream.flush()


def receive(stream):
    """Read one packet from the provided binary pipe."""
    return pickle.load(stream)
