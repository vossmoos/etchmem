"""Model objects for the cascade.

``openai:`` and ``mistral:`` model strings (``openai:gpt-5-mini``,
``mistral:mistral-5-nano``) are built here, with one connection pool per event
loop: etchmem calls its models from several threads. Any other provider's
string is handed to Pydantic AI as-is.

``ETCHMEM_RELAX_CHAT_METADATA`` builds every ``openai:`` model with one shared
HTTP client that tolerates OpenAI-compatible gateways. Those gateways sometimes
attach a chat ``metadata`` object whose values are not strings; the OpenAI SDK
types that field as a string map and rejects the whole reply. A metadata object
that is already a string map is left as it is, so a real OpenAI response is
unchanged. Other providers are never wrapped.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import weakref

import httpx
import httpx2

from app.config import settings

logger = logging.getLogger(__name__)


def _string_map(value: object) -> bool:
    return isinstance(value, dict) and all(isinstance(item, str) for item in value.values())


class RelaxChatMetadata(httpx.AsyncBaseTransport):
    """Drop a chat-completion ``metadata`` object the OpenAI SDK would reject."""

    def __init__(self, inner: httpx.AsyncBaseTransport | None = None) -> None:
        self._inner = inner or httpx.AsyncHTTPTransport()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await self._inner.handle_async_request(request)
        if "application/json" not in response.headers.get("content-type", ""):
            return response
        body = b"".join([chunk async for chunk in response.stream])
        await response.aclose()
        try:
            data = json.loads(body)
        except ValueError:
            data = None
        if isinstance(data, dict) and "metadata" in data and not _string_map(data["metadata"]):
            data.pop("metadata")
            body = json.dumps(data).encode("utf-8")
        headers = [(key, value) for key, value in response.headers.multi_items()
                   if key.lower() not in ("content-length", "transfer-encoding", "content-encoding")]
        return httpx.Response(response.status_code, headers=headers, content=body, request=request,
                              extensions=response.extensions)


class _LoopLocal:
    """One connection pool per event loop, behind one client.

    etchmem calls its models from several threads (the extraction pool, the worker's
    ``to_thread`` ticks, consolidation), and each thread runs its own loop. A pooled connection
    belongs to the loop that opened it: reused from another loop, the call fails ("bound to a
    different event loop") or waits until the request timeout. A loop's pool goes away with the
    loop."""

    def __init__(self, factory) -> None:
        self._factory = factory
        self._pools: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        self._lock = threading.Lock()

    def _pool(self):
        loop = asyncio.get_running_loop()
        with self._lock:
            pool = self._pools.get(loop)
            if pool is None:
                pool = self._pools[loop] = self._factory()
            return pool

    async def handle_async_request(self, request):
        return await self._pool().handle_async_request(request)

    async def aclose(self) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        with self._lock:
            pool = self._pools.pop(loop, None)
        if pool is not None:
            await pool.aclose()


class LoopLocalTransport(_LoopLocal, httpx2.AsyncBaseTransport):
    """:class:`_LoopLocal` for the ``httpx2`` clients the OpenAI SDK uses."""


class _LegacyLoopLocalTransport(_LoopLocal, httpx.AsyncBaseTransport):
    """:class:`_LoopLocal` for the legacy ``httpx`` client of ``ETCHMEM_RELAX_CHAT_METADATA``."""


def _api_key(env: str = "OPENAI_API_KEY", configured: str | None = None) -> str:
    # A missing key must not stop startup.
    key = (configured or os.environ.get(env) or "").strip()
    if not key:
        provider = env.split("_")[0].lower()
        logger.error("%s is not set: %s models will refuse every call.", env, provider)
        key = f"missing-{env}"
    return key


def _mistral_model(name: str):
    """What Pydantic AI builds for "mistral:<name>", with one connection pool per event loop.
    Its own client shares one pool between every thread, so parallel extraction calls fail
    ("bound to a different event loop")."""
    from pydantic_ai.models import get_user_agent
    from pydantic_ai.models.mistral import MistralModel
    from pydantic_ai.providers.mistral import MistralProvider

    client = httpx2.AsyncClient(
        transport=LoopLocalTransport(httpx2.AsyncHTTPTransport),
        timeout=httpx2.Timeout(600.0, connect=5.0),
        headers={"User-Agent": get_user_agent()},
    )
    key = _api_key("MISTRAL_API_KEY", settings.mistral_api_key)
    return MistralModel(name, provider=MistralProvider(api_key=key, http_client=client))


def model_for(spec: str):
    """The argument for ``Agent(...)``: an OpenAI or Mistral model, or the string itself."""
    spec = (spec or "").strip()
    provider, sep, name = spec.partition(":")
    if sep and provider == "mistral" and name:
        return _mistral_model(name)
    if not (sep and provider == "openai" and name):
        return spec
    from pydantic_ai.models import get_user_agent
    from pydantic_ai.providers.openai import OpenAIProvider

    if settings.relax_chat_metadata:
        from pydantic_ai.models.openai import OpenAIChatModel

        # Same timeouts and User-Agent as Pydantic AI's own client. Identity encoding
        # because this transport rewrites the JSON body. base_url None keeps
        # OPENAI_BASE_URL (or api.openai.com).
        client = httpx.AsyncClient(
            transport=RelaxChatMetadata(_LegacyLoopLocalTransport(httpx.AsyncHTTPTransport)),
            timeout=httpx.Timeout(600.0, connect=5.0),
            headers={"User-Agent": get_user_agent(), "Accept-Encoding": "identity"},
        )
        return OpenAIChatModel(name, provider=OpenAIProvider(api_key=_api_key(), http_client=client))

    # What Pydantic AI builds for "openai:<name>" (the Responses API), with one connection pool
    # per event loop instead of one shared by every thread.
    from pydantic_ai.models.openai import OpenAIResponsesModel

    client = httpx2.AsyncClient(
        transport=LoopLocalTransport(httpx2.AsyncHTTPTransport),
        timeout=httpx2.Timeout(600.0, connect=5.0),
        headers={"User-Agent": get_user_agent()},
    )
    return OpenAIResponsesModel(name, provider=OpenAIProvider(api_key=_api_key(), http_client=client))
