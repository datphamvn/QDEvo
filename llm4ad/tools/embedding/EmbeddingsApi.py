from __future__ import annotations

import os
import json
import time
import http.client
import urllib.parse
from typing import Any, List, Optional, Union

import numpy as np


class EmbeddingsApi:
    """
    Small client for calling an OpenAI-compatible ``/v1/embeddings`` endpoint.
    This class is focused only on embeddings calls and does not depend on litellm.
    """

    def __init__(self, api_key: str, api_base: str, model: str, timeout: int = 60, retries: int = 2):
        """
        Args:
            api_key: Bearer API key.
            api_base: Host or full base URL (e.g. "api.example.com" or "https://api.example.com/v1").
            model: Model name to request.
            timeout: HTTP connection timeout (seconds).
            retries: Number of retry attempts on transient failures.
        """
        self._key = api_key
        self._api_base = api_base
        self._model = model
        self._timeout = timeout
        self._retries = max(0, int(retries))


    def _normalize_host_and_path(self) -> tuple[str, str, str]:
        """Return (scheme, host, base_path) given self._api_base which may contain scheme/path."""
        if "://" in self._api_base:
            parsed = urllib.parse.urlparse(self._api_base)
            scheme = parsed.scheme or "https"
            host = parsed.netloc
            base_path = parsed.path.rstrip("/")
        else:
            scheme = "https"
            host = self._api_base
            base_path = ""
        return scheme, host, base_path

    def embed(self, texts: Union[str, List[str]], input_type: Optional[str] = None) -> Union[np.ndarray, List[np.ndarray]]:
        """
        Request embeddings for one or multiple inputs.

        Returns:
            numpy.ndarray for single input or list[numpy.ndarray] for multiple inputs.

        Raises:
            RuntimeError or underlying exception on failure.
        """
        single = False
        if isinstance(texts, str):
            inputs = [texts]
            single = True
        else:
            inputs = list(texts)

        scheme, host, base_path = self._normalize_host_and_path()
        # Build the request path, tolerating base URLs that already include an
        # OpenAI-style version prefix (e.g. ".../v1") or the full embeddings path.
        if base_path.endswith("/embeddings"):
            endpoint = base_path
        elif base_path.endswith("/v1"):
            endpoint = base_path + "/embeddings"
        else:
            endpoint = base_path + "/v1/embeddings"
        endpoint = "/" + endpoint.lstrip("/")

        payload = {"model": self._model, "input": inputs}
        if input_type is not None:
            payload["input_type"] = input_type
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self._key}",
            "Content-Type": "application/json",
            "User-Agent": "LLM4AD-EmbeddingsClient/1.0"
        }

        last_err: Optional[Exception] = None
        attempts = self._retries + 1
        for attempt in range(1, attempts + 1):
            try:
                if scheme == "http":
                    conn = http.client.HTTPConnection(host, timeout=self._timeout)
                else:
                    conn = http.client.HTTPSConnection(host, timeout=self._timeout)
                conn.request("POST", endpoint, body, headers)
                res = conn.getresponse()
                resp_bytes = res.read()
                conn.close()

                if res.status < 200 or res.status >= 300:
                    last_err = RuntimeError(f"Embeddings API returned status {res.status}: {resp_bytes.decode('utf-8', errors='ignore')}")
                    time.sleep(0.5)
                    continue

                data = json.loads(resp_bytes.decode("utf-8"))
                if not isinstance(data, dict) or "data" not in data or not isinstance(data["data"], list):
                    last_err = RuntimeError("Unexpected embeddings API response format")
                    time.sleep(0.5)
                    continue

                embeddings: List[np.ndarray] = []
                for item in data["data"]:
                    emb = item.get("embedding")
                    if emb is None:
                        raise RuntimeError("Missing 'embedding' in response item")
                    embeddings.append(np.array(emb, dtype=float))

                return embeddings[0] if single else embeddings

            except Exception as e:
                last_err = e
                time.sleep(0.5)

        raise last_err if last_err is not None else RuntimeError("Embeddings request failed")