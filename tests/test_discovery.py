import asyncio

import httpx
import pytest

from wirellm.config import Settings
from wirellm.discovery import probe_backend


@pytest.mark.parametrize("name,port", [("sglang", 30000), ("tabbyapi", 5000), ("localai", 8080)])
def test_discover_openai_engines(name, port):
    engines = Settings(backend_host="test.local").default_engines()
    backend = next((n, t, url) for n, t, url in engines if n == name)

    def respond(request):
        assert str(request.url) == f"http://test.local:{port}/v1/models"
        return httpx.Response(200, json={"data": [{"id": "model-a"}, {"id": "model-b"}]})

    async def discover():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            n, kind, url = backend
            return await probe_backend({"name": n, "engine_type": kind, "base_url": url}, client=client)

    result = asyncio.run(discover())
    assert result["online"]
    assert result["models"] == ["model-a", "model-b"]
