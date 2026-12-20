"""One HTTP client used from several threads, each with its own event loop (etchmem's extraction
pool, the worker's to_thread calls, consolidation). A pooled connection belongs to the loop that
opened it: reused from another loop the call fails ("bound to a different event loop") or waits
for the request timeout. app.llm keeps one pool per loop."""
from __future__ import annotations

import asyncio
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx2
import pytest

from app.llm import LoopLocalTransport


class _KeepAlive(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep the connection open, so the pool reuses it

    def do_GET(self):  # noqa: N802
        body = b"ok"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _KeepAlive)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/"
    srv.shutdown()


def _from_threads(client, url, n=4) -> list:
    """Each thread runs its own loop, kept open like pydantic-ai's run_sync keeps it."""
    out: list = []

    def work():
        loop = asyncio.new_event_loop()
        try:
            for _ in range(3):
                r = loop.run_until_complete(asyncio.wait_for(client.get(url), 5))
                out.append(r.status_code)
        except Exception as exc:  # noqa: BLE001
            out.append(type(exc).__name__)

    for _ in range(n):  # one after another: the second thread reuses the first one's connection
        t = threading.Thread(target=work)
        t.start()
        t.join()
    return out


def test_one_shared_pool_breaks_across_loops(server):
    client = httpx2.AsyncClient(timeout=5)
    got = _from_threads(client, server)
    assert any(x != 200 for x in got), got  # the bug this module exists for


def test_one_pool_per_loop_works_across_loops(server):
    client = httpx2.AsyncClient(timeout=5, transport=LoopLocalTransport(httpx2.AsyncHTTPTransport))
    assert _from_threads(client, server) == [200] * 12
