"""JSON over HTTP for the served backends, with the standard library only."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request


class ServerError(RuntimeError):
    pass


def post_json(url: str, payload: dict, timeout: float = 240.0, headers: dict | None = None, retries: int = 3):
    """POST JSON and return the decoded answer. A dropped or refused connection is tried again, with a short wait;
    an answer with an error status is not."""
    data = json.dumps(payload).encode()
    for attempt in range(retries + 1):
        request = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json", **(headers or {})}, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode())
        except urllib.error.HTTPError as error:
            raise ServerError(f"{url} answered {error.code}: {error.read().decode(errors='replace')[:500]}") from error
        except (urllib.error.URLError, ConnectionError) as error:
            if attempt == retries:
                raise ServerError(f"{url} could not be reached: {getattr(error, 'reason', error)}") from error
            time.sleep(0.2 * (2**attempt))


def post_control(
    url: str, payload: dict | None = None, timeout: float = 240.0, headers: dict | None = None, retries: int = 3
) -> dict:
    """POST JSON to a server control endpoint (weight reload, LoRA load/unload, cache flush), accepting either a JSON
    object or a plain-text / empty 200 OK answer (which vLLM and SGLang return on several control routes)."""
    data = json.dumps({} if payload is None else payload).encode()
    for attempt in range(retries + 1):
        request = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json", **(headers or {})}, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                text = response.read().decode(errors="replace").strip()
                if not text:
                    return {}
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError:
                    return {"message": text}
                return parsed if isinstance(parsed, dict) else {"result": parsed}
        except urllib.error.HTTPError as error:
            raise ServerError(f"{url} answered {error.code}: {error.read().decode(errors='replace')[:500]}") from error
        except (urllib.error.URLError, ConnectionError) as error:
            if attempt == retries:
                raise ServerError(f"{url} could not be reached: {getattr(error, 'reason', error)}") from error
            time.sleep(0.2 * (2**attempt))


def get_json(url: str, timeout: float = 30.0, headers: dict | None = None):
    request = urllib.request.Request(url, headers=headers or {}, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as error:
        raise ServerError(f"{url} answered {error.code}: {error.read().decode(errors='replace')[:500]}") from error
    except urllib.error.URLError as error:
        raise ServerError(f"{url} could not be reached: {error.reason}") from error
