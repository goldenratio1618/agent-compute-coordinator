"""Desktop user activity, from the Wayland compositor's idle notifications.

Speaks just enough of the Wayland wire protocol (no dependencies) to ask the
compositor for an `ext_idle_notifier_v1` notification: "idled" after
`timeout_ms` without keyboard, mouse or touch input, "resumed" on the next
input. Version 2's input-only notification is used when offered, so idle
inhibitors (video players, games) do not count as activity.
"""

from __future__ import annotations

import os
import socket
import struct

DISPLAY, REGISTRY, SYNC, SEAT, NOTIFIER, NOTIFICATION = 1, 2, 3, 4, 5, 6


class WaylandError(RuntimeError):
    pass


def _string(text: str) -> bytes:
    raw = text.encode() + b"\0"
    return struct.pack("<I", len(raw)) + raw + b"\0" * (-len(raw) % 4)


def _read_string(payload: bytes, pos: int) -> tuple[str, int]:
    (n,) = struct.unpack_from("<I", payload, pos)
    text = payload[pos + 4:pos + 4 + n - 1].decode(errors="replace")
    return text, pos + 4 + n + (-n % 4)


class Connection:
    def __init__(self):
        name = os.environ.get("WAYLAND_DISPLAY", "wayland-0")
        path = name if name.startswith("/") else os.path.join(os.environ["XDG_RUNTIME_DIR"], name)
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(path)
        self.buf = b""

    def close(self):
        self.sock.close()

    def send(self, obj: int, opcode: int, payload: bytes = b"") -> None:
        self.sock.sendall(struct.pack("<II", obj, (8 + len(payload)) << 16 | opcode) + payload)

    def events(self):
        """Yield (object, opcode, payload) forever; raise when the compositor goes away."""
        while True:
            while len(self.buf) >= 8:
                obj, word = struct.unpack_from("<II", self.buf)
                size, opcode = word >> 16, word & 0xFFFF
                if len(self.buf) < size:
                    break
                payload, self.buf = self.buf[8:size], self.buf[size:]
                if obj == DISPLAY and opcode == 0:
                    _, code = struct.unpack_from("<II", payload)
                    raise WaylandError(f"protocol error {code}: {_read_string(payload, 8)[0]}")
                yield obj, opcode, payload
            chunk = self.sock.recv(4096)
            if not chunk:
                raise WaylandError("compositor closed the connection")
            self.buf += chunk


def watch(timeout_ms: int, on_change) -> None:
    """Call on_change(True) once connected (input counts as recent until the
    compositor says otherwise), then on_change(False) after `timeout_ms`
    without input and on_change(True) when input resumes. Blocks until the
    connection fails, then raises."""
    conn = Connection()
    try:
        conn.send(DISPLAY, 1, struct.pack("<I", REGISTRY))   # wl_display.get_registry
        conn.send(DISPLAY, 0, struct.pack("<I", SYNC))       # wl_display.sync
        globals_: dict[str, tuple[int, int]] = {}
        events = conn.events()
        for obj, opcode, payload in events:
            if obj == REGISTRY and opcode == 0:               # wl_registry.global
                (name,) = struct.unpack_from("<I", payload)
                iface, pos = _read_string(payload, 4)
                (version,) = struct.unpack_from("<I", payload, pos)
                globals_.setdefault(iface, (name, version))
            elif obj == SYNC and opcode == 0:                 # wl_callback.done
                break
        if "ext_idle_notifier_v1" not in globals_ or "wl_seat" not in globals_:
            raise WaylandError("compositor offers no ext_idle_notifier_v1 or wl_seat")

        def bind(iface: str, version: int, new_id: int) -> None:
            name, _ = globals_[iface]
            conn.send(REGISTRY, 0, struct.pack("<I", name) + _string(iface)
                      + struct.pack("<II", version, new_id))

        notifier_version = min(globals_["ext_idle_notifier_v1"][1], 2)
        bind("wl_seat", 1, SEAT)
        bind("ext_idle_notifier_v1", notifier_version, NOTIFIER)
        # get_input_idle_notification (v2, ignores inhibitors) or get_idle_notification
        conn.send(NOTIFIER, 2 if notifier_version >= 2 else 1,
                  struct.pack("<III", NOTIFICATION, timeout_ms, SEAT))
        on_change(True)
        for obj, opcode, _ in events:
            if obj == NOTIFICATION:
                on_change(opcode == 1)                        # 0 = idled, 1 = resumed
    finally:
        conn.close()
