"""Bound the queue's wait for untrusted HTTP origins, including trickle responses."""

import socket
import threading
import time
from concurrent.futures import Future, TimeoutError


# A DNS resolver or a proxy can block before we have a socket to shut down.
# Keep those calls off the ComfyUI queue and bound any stranded workers.
_SLOTS = threading.BoundedSemaphore(4)


class FetchDeadline:
    def __init__(self, expires):
        self.expires = expires
        self._socket = None

    def remaining(self):
        return max(0, self.expires - time.monotonic())

    def watch(self, response):
        # Only inspect the current private, single-use session's transport. An
        # HTTP/1.0 or Connection: close response may own the socket itself.
        raw = response.raw
        sock = getattr(getattr(raw, "connection", None), "sock", None)
        if sock is None:
            fp = getattr(getattr(raw, "_fp", None), "fp", None)
            sock = getattr(getattr(fp, "raw", None), "_sock", None)
        self._socket = sock
        return self.remaining() > 0

    def run(self, fetch, *args):
        if not self.remaining() or not _SLOTS.acquire(blocking=False):
            return None
        result = Future()

        def worker():
            try:
                value = fetch(self, *args) if self.remaining() else None
            except Exception as exc:
                result.set_exception(exc)
            else:
                result.set_result(value)
            finally:
                _SLOTS.release()

        try:
            threading.Thread(target=worker, name="LiveSearch fetch", daemon=True).start()
        except RuntimeError:
            _SLOTS.release()
            raise
        try:
            return result.result(timeout=self.remaining())
        except TimeoutError:
            # requests read timeouts only bound inactivity. Wake a blocked read
            # without waiting for Response.close() to acquire the reader's lock.
            sock = self._socket
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except (OSError, ValueError, AttributeError):
                    pass
            return None
