"""The only module that talks to a model.

OpenAI-compatible, so Ollama (default), Grok/xAI, OpenAI or any compatible
endpoint works by changing .env:

    LLM_PROVIDER=openai_compatible | none
    LLM_BASE_URL=http://localhost:11434/v1
    LLM_MODEL=qwen3.5:9b
    LLM_API_KEY=ollama

Reliability rules for small local models: temperature 0, JSON validated with
Pydantic, one retry that shows the model its validation error, then give up
(callers fall back to showing raw report text).
"""
import base64
import json
import os
import re
import time
from functools import lru_cache
from typing import Type

from pydantic import BaseModel, ValidationError

import config  # noqa: F401  (loads .env)

PROVIDER = os.environ.get("LLM_PROVIDER", "openai_compatible")
BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1")
MODEL = os.environ.get("LLM_MODEL", "qwen3.5:9b")
API_KEY = os.environ.get("LLM_API_KEY", "ollama")

THINK_RE = re.compile(r"<think>.*?</think>", re.S)


@lru_cache(maxsize=1)
def _client():
    from openai import OpenAI
    return OpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=300, max_retries=1)


_status = {"ok": None, "checked": 0.0, "detail": ""}

# ------------------------------------------------------------------ claude_cli provider
# Uses the local Claude Code login via `claude -p` (no API key, no download).
# ANTHROPIC_API_KEY is removed from the child env so the login is used.
import shutil
import subprocess
import tempfile

CLAUDE = shutil.which("claude")


def _claude_cli(system: str, prompt: str, image_paths: list[str] = (), timeout: int = 240) -> str:
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
    cmd = [CLAUDE, "-p", "--output-format", "json", "--no-session-persistence"]
    if system:
        cmd += ["--system-prompt", system]
    if MODEL and PROVIDER == "claude_cli" and MODEL not in ("default", ""):
        cmd += ["--model", MODEL]
    if image_paths:
        cmd += ["--tools", "Read", "--allowedTools", "Read", "--add-dir", str(os.path.dirname(image_paths[0]))]
        prompt = "Use the Read tool to view these image files first: " + ", ".join(image_paths) + "\n\n" + prompt
    else:
        cmd += ["--tools", ""]
    r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                       env=env, timeout=timeout, cwd=tempfile.gettempdir())
    d = json.loads(r.stdout or "{}")
    if d.get("is_error"):
        raise RuntimeError(d.get("result") or "claude CLI error")
    return d.get("result") or ""


def _flatten(messages: list[dict]) -> tuple[str, str, list[str]]:
    """OpenAI-style messages -> (system, transcript prompt, image files)."""
    system, parts, images = "", [], []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            txt = []
            for blk in c:
                if blk.get("type") == "text":
                    txt.append(blk["text"])
                elif blk.get("type") == "image_url":
                    data = blk["image_url"]["url"].split(",", 1)[1]
                    fd, path = tempfile.mkstemp(suffix=".png", prefix="bw_")
                    with os.fdopen(fd, "wb") as fh:
                        fh.write(base64.b64decode(data))
                    images.append(path)
            c = "\n".join(txt)
        if m["role"] == "system":
            system += (c or "") + "\n"
        else:
            parts.append(f"[{m['role'].upper()}]\n{c}")
    return system.strip(), "\n\n".join(parts), images


def available(force: bool = False) -> bool:
    """Ping once (re-checked at most every 30 s)."""
    if PROVIDER == "none":
        _status.update(ok=False, detail="LLM_PROVIDER=none (offline mode)")
        return False
    if PROVIDER == "claude_cli":
        ok = CLAUDE is not None
        _status.update(ok=ok, checked=time.time(),
                       detail="connected (Claude Code login)" if ok else "claude CLI not found")
        return ok
    if not force and _status["ok"] is not None and time.time() - _status["checked"] < 30:
        return _status["ok"]
    try:
        ids = [m.id for m in _client().models.list().data]
        ok = any(i == MODEL or i.split(":")[0] == MODEL.split(":")[0] for i in ids)
        detail = "connected" if ok else f"model {MODEL} not pulled (have: {', '.join(ids) or 'none'})"
    except Exception as e:  # noqa: BLE001
        ok, detail = False, f"endpoint unreachable ({type(e).__name__})"
    _status.update(ok=ok, checked=time.time(), detail=detail)
    return ok


def status() -> str:
    available()
    if PROVIDER == "claude_cli":
        return f"Claude (via Claude Code) · {MODEL or 'default model'} · {_status['detail']}"
    host = "Ollama" if "11434" in BASE_URL else BASE_URL.split("//")[-1].split("/")[0]
    return f"{host} · {MODEL} · {_status['detail']}"


def _clean(text: str) -> str:
    return THINK_RE.sub("", text or "").strip()


def chat(messages: list[dict], json_model: Type[BaseModel] | None = None,
         temperature: float = 0.0, max_tokens: int = 2048, think: bool = False) -> dict:
    """Returns {"text", "data" (validated model or None), "error"}.

    With json_model, the reply must be JSON matching it; one retry with the
    validation error, then data=None and error set."""
    if not available():
        return {"text": "", "data": None, "error": "offline"}
    if PROVIDER == "claude_cli":
        return _chat_cli(messages, json_model)
    kw = {}
    if json_model is not None:
        kw["response_format"] = {"type": "json_schema", "json_schema": {
            "name": json_model.__name__, "schema": json_model.model_json_schema()}}
    # Qwen3.x thinking mode is slow; off unless asked for.
    extra = {"think": think} if "11434" in BASE_URL else {}
    msgs = list(messages)
    last_err = None
    for attempt in range(2):
        try:
            r = _client().chat.completions.create(
                model=MODEL, messages=msgs, temperature=temperature,
                max_tokens=max_tokens, extra_body=extra or None, **kw)
        except Exception as e:  # noqa: BLE001
            if kw and attempt == 0:  # endpoint may not support json_schema
                kw = {"response_format": {"type": "json_object"}}
                last_err = str(e)
                continue
            return {"text": "", "data": None, "error": f"{type(e).__name__}: {e}"}
        text = _clean(r.choices[0].message.content)
        if json_model is None:
            return {"text": text, "data": None, "error": None}
        m = re.search(r"\{.*\}", text, re.S)
        try:
            return {"text": text, "data": json_model.model_validate_json(m.group(0) if m else text),
                    "error": None}
        except (ValidationError, ValueError) as e:
            last_err = str(e)[:800]
            msgs = msgs + [{"role": "assistant", "content": text},
                           {"role": "user", "content":
                            f"That JSON failed validation:\n{last_err}\nReturn only corrected JSON."}]
    return {"text": "", "data": None, "error": f"invalid JSON after retry: {last_err}"}


def _chat_cli(messages, json_model):
    system, prompt, images = _flatten(messages)
    if json_model is not None:
        prompt += ("\n\nReturn ONLY a JSON object (no prose, no code fences) matching this JSON Schema:\n"
                   + json.dumps(json_model.model_json_schema()))
    last_err = None
    try:
        for attempt in range(2):
            try:
                text = _clean(_claude_cli(system, prompt, images))
            except Exception as e:  # noqa: BLE001
                return {"text": "", "data": None, "error": f"{type(e).__name__}: {e}"}
            if json_model is None:
                return {"text": text, "data": None, "error": None}
            m = re.search(r"\{.*\}", text, re.S)
            try:
                return {"text": text, "data": json_model.model_validate_json(m.group(0) if m else text),
                        "error": None}
            except (ValidationError, ValueError) as e:
                last_err = str(e)[:800]
                prompt += f"\n\n[ASSISTANT]\n{text}\n\n[USER]\nThat JSON failed validation:\n{last_err}\nReturn only corrected JSON."
        return {"text": "", "data": None, "error": f"invalid JSON after retry: {last_err}"}
    finally:
        for p in images:
            try:
                os.remove(p)
            except OSError:
                pass


def image_part(png_bytes: bytes) -> dict:
    """Image content block for vision-capable models."""
    return {"type": "image_url",
            "image_url": {"url": "data:image/png;base64," + base64.b64encode(png_bytes).decode()}}


if __name__ == "__main__":
    print(status())
    if available():
        class Ping(BaseModel):
            reply: str
        t = time.time()
        out = chat([{"role": "user", "content": 'Return JSON {"reply": "BridgeWatch online"}'}], Ping)
        print(out["data"], out["error"], f"{time.time() - t:.1f}s")
