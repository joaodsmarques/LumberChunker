"""Fail tests if any code tries to connect beyond loopback."""

import socket

_connect = socket.socket.connect
_connect_ex = socket.socket.connect_ex


def _guard(address):
    if isinstance(address, tuple) and address[0] not in {"127.0.0.1", "localhost", "::1"}:
        raise AssertionError("Offline tests attempted a non-local connection.")


def connect(self, address):
    _guard(address)
    return _connect(self, address)


def connect_ex(self, address):
    _guard(address)
    return _connect_ex(self, address)


socket.socket.connect = connect
socket.socket.connect_ex = connect_ex
