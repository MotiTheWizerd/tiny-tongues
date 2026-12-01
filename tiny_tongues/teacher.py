"""Server-configured teacher connection for the Lab dataset editor."""

import json
import os
from urllib.request import HTTPRedirectHandler, Request, build_opener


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
