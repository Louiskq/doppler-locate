"""Resumable sequential reader over several HTTP parts (a tar split into .aa/.ab/... files)."""

from __future__ import annotations

import http.client
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence


class PartsStream:
    """File-like object (read-only, forward-only) that concatenates `urls` in order.

    A multi-GB download can drop mid-stream; on any network error the current part is re-requested
    with a `Range` header from the byte already received, so the consumer never sees a gap.
    """

    def __init__(
        self,
        urls: Sequence[str],
        sizes: Sequence[int | None] | None = None,
        user_agent: str = "doppler-locate/0.1",
        retries: int = 8,
        timeout: float = 60.0,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.urls = list(urls)
        self.sizes: list[int | None] = list(sizes) if sizes else [None] * len(self.urls)
        self.user_agent, self.retries, self.timeout, self._sleep = user_agent, retries, timeout, sleep
        self.idx = 0  # current part
        self.pos = 0  # bytes already consumed from the current part
        self.total = 0  # bytes consumed overall
        self.resumes = 0
        self._resp = None

    def _close(self) -> None:
        if self._resp is not None:
            try:
                self._resp.close()
            finally:
                self._resp = None

    def _open(self) -> None:
        headers = {"User-Agent": self.user_agent}
        if self.pos > 0:
            headers["Range"] = f"bytes={self.pos}-"
        self._resp = urllib.request.urlopen(
            urllib.request.Request(self.urls[self.idx], headers=headers), timeout=self.timeout
        )
        if self.pos > 0 and getattr(self._resp, "status", 200) != 206:
            self._close()
            raise OSError("server ignored the Range header; cannot resume")
        if self.sizes[self.idx] is None:
            length = self._resp.headers.get("Content-Length")
            if length is not None:
                self.sizes[self.idx] = self.pos + int(length)

    def read(self, n: int = 1 << 20) -> bytes:
        if n is None or n < 0:
            n = 1 << 20
        failures = 0
        while True:
            if self.idx >= len(self.urls):
                return b""
            try:
                if self._resp is None:
                    self._open()
                data = self._resp.read(n)
            except urllib.error.HTTPError as e:
                if 400 <= e.code < 500 and e.code != 429:
                    raise  # a missing/forbidden part will not fix itself
                data, err = None, e
            except (OSError, http.client.HTTPException) as e:  # incl. URLError, timeouts, IncompleteRead
                data, err = None, e
            if data is None:
                self._close()
                failures += 1
                self.resumes += 1
                if failures > self.retries:
                    raise err
                self._sleep(min(2.0**failures, 30.0))
                continue
            if data:
                self.pos += len(data)
                self.total += len(data)
                return data
            size = self.sizes[self.idx]
            if size is not None and self.pos < size:  # connection ended early: resume
                self._close()
                failures += 1
                self.resumes += 1
                if failures > self.retries:
                    raise OSError(f"part {self.idx} ended at {self.pos} of {size} bytes")
                continue
            self._close()
            self.idx += 1
            self.pos = 0
            failures = 0

    def close(self) -> None:
        self._close()
