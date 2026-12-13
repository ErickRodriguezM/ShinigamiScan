"""Private-mode guard (best effort, defence in depth; not a security boundary).

Enable with MUSCLECODE_PRIVATE=1 before touching real case data. It blocks:
  * file writes (open in w/a/x/+ mode) except to /dev/null
  * outbound network connections (loopback allowed for local UI)
Case data must still only be handled in memory by the caller.
"""
import builtins, io, os, socket

_ENABLED = False


def enabled() -> bool:
    return _ENABLED


def enforce() -> None:
    global _ENABLED
    if _ENABLED:
        return
    real_open = builtins.open

    def guarded_open(file, mode="r", *a, **k):
        if any(c in str(mode) for c in "wax+") and str(file) != os.devnull:
            raise PermissionError(f"private mode: write blocked ({file})")
        return real_open(file, mode, *a, **k)

    builtins.open = guarded_open
    io.open = guarded_open
    real_connect = socket.socket.connect

    def guarded_connect(self, addr):
        host = addr[0] if isinstance(addr, tuple) else str(addr)
        if host not in ("127.0.0.1", "::1", "localhost"):
            raise PermissionError(f"private mode: network blocked ({host})")
        return real_connect(self, addr)

    socket.socket.connect = guarded_connect
    _ENABLED = True


if os.environ.get("MUSCLECODE_PRIVATE") == "1":
    enforce()
