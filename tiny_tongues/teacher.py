"""Server-configured teacher connection for the Lab dataset editor."""

import json
import os
from urllib.request import HTTPRedirectHandler, Request, build_opener


OPENROUTER_API = "https://openrouter.ai/api/v1"


def openrouter_models() -> list[dict[str, str]]:
    url = f"{OPENROUTER_API}/models?input_modalities=text&output_modalities=text"
    with build_opener(NoRedirects()).open(url, timeout=15) as response:
        catalog = json.loads(response.read(8_000_000))["data"]
    return [{"id": model["id"], "name": model["name"]} for model in catalog]


def openrouter_settings(model: str) -> tuple[str, str, str] | None:
    key = os.environ.get("OPENROUTER_API_KEY")
    return (f"{OPENROUTER_API}/chat/completions", model, key) if key else None


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def teacher_settings() -> tuple[str, str, str] | None:
    url = os.environ.get("TINY_TONGUES_TEACHER_URL")
    model = os.environ.get("TINY_TONGUES_TEACHER_MODEL")
    key = os.environ.get("TINY_TONGUES_TEACHER_API_KEY")
    return (url, model, key) if url and model and key else None


def generate_examples(settings: tuple[str, str, str], prompt: str) -> str:
    url, model, key = settings
    request = Request(
        url,
        data=json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
        }).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    with build_opener(NoRedirects()).open(request, timeout=90) as response:
        result = json.loads(response.read(2_000_000))
    content = result["choices"][0]["message"]["content"]
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Teacher returned no text")
    return content
