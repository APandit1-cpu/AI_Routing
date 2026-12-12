import json
import os
import time
from threading import Lock

import requests
from dotenv import load_dotenv
from flask import Flask, Response, abort, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

from providers import PROVIDER_SPECS
from routing import ROUTES, recommend

load_dotenv()
app = Flask(__name__)
app.logger.setLevel("INFO")
app.config["MAX_CONTENT_LENGTH"] = 256 * 1024
GATEWAY = "https://ai-gateway.vercel.sh/v1"
ZEN = "https://opencode.ai/zen/go/v1"
catalog_lock = Lock()
catalog_until = 0
catalog_ids = None


def gateway_models():
    global catalog_ids, catalog_until
    with catalog_lock:
        if time.monotonic() >= catalog_until:
            try:
                response = requests.get(GATEWAY + "/models", timeout=(2, 4))
                response.raise_for_status()
                ids = {m["id"] for m in response.json()["data"] if m.get("type") == "language"}
                if not ids:
                    raise ValueError("Empty catalog")
                catalog_ids = ids
                catalog_until = time.monotonic() + 3600
            except (requests.RequestException, ValueError, KeyError, TypeError):
                catalog_until = time.monotonic() + 60
    return {name: [mid for mid in spec["gateway"] if catalog_ids is None or mid in catalog_ids]
            for name, spec in ROUTES.items()}


@app.after_request
def headers(response):
    response.headers.update({
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "no-referrer",
        "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'",
    })
    return response


@app.errorhandler(HTTPException)
def http_error(error):
    return jsonify(error=error.description), error.code


@app.errorhandler(requests.RequestException)
def upstream_error(error):
    status = error.response.status_code if error.response is not None else 502
    messages = {401: "The provider rejected this key.", 403: "This key cannot use that model.",
                402: "The provider requires credits.", 429: "Provider rate limit reached. Try again shortly."}
    app.logger.warning("Upstream request failed (status %s)", status)
    return jsonify(error=messages.get(status, "The provider could not complete this request.")), status if status in messages else 502


def body():
    data = request.get_json()
    if not isinstance(data, dict):
        abort(400, "Expected a JSON object.")
    return data


def field(data, name, limit, required=True):
    value = data.get(name) or ""
    if not isinstance(value, str) or len(value) > limit or (required and not value.strip()):
        abort(400, f"Invalid {name} (maximum {limit} characters).")
    return value.strip()


def server_key(env):
    return os.getenv(env) if os.getenv("ALLOW_SERVER_KEYS") == "1" else None


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.get("/provider_specs")
def specs():
    models = gateway_models()
    return jsonify({name: {**{k: spec[k] for k in ("submodels", "default_submodel", "opencode")},
                           "gateway": models[name], "task": ROUTES[name]["task"]}
                    for name, spec in PROVIDER_SPECS.items()})


@app.get("/key_status")
def keys():
    return jsonify({name: {"regular": bool(server_key(spec["native_key_env"])),
                           "gateway": bool(server_key("AI_GATEWAY_API_KEY")),
                           "opencode": bool(spec["opencode"] and server_key("OPENCODE_API_KEY"))}
                    for name, spec in PROVIDER_SPECS.items()})


@app.post("/predict")
def predict():
    data = body()
    prompt = field(data, "prompt", 32000)
    eligible = data.get("eligible", list(ROUTES))
    if not isinstance(eligible, list) or not eligible or any(not isinstance(n, str) or n not in ROUTES for n in eligible):
        abort(400, "Choose at least one available model family.")
    best, scores, reason = recommend(prompt, eligible, data.get("mode", "balanced"), task=data.get("task", "regular"))
    return jsonify(prompt=prompt, best_model=best, scores=scores, reason=reason)


def conversation(data):
    history = data.get("history", [])
    if not isinstance(history, list) or len(history) > 16:
        abort(400, "History can contain up to 16 messages.")
    messages = []
    for item in history:
        if not isinstance(item, dict) or item.get("role") not in ("user", "assistant"):
            abort(400, "Invalid message history.")
        messages.append({"role": item["role"], "content": field(item, "content", 32000)})
    return messages + [{"role": "user", "content": field(data, "message", 32000)}]


def log_completion(model, started, usage):
    usage = usage if isinstance(usage, dict) else {}
    counts = [usage.get(key) for key in ("prompt_tokens", "completion_tokens", "input_tokens", "output_tokens")]
    counts = [v if type(v) is int else None for v in counts]
    app.logger.info("Completed model=%s elapsed_ms=%d input_tokens=%s output_tokens=%s",
                    model, 1000 * (time.monotonic() - started), counts[0] or counts[2], counts[1] or counts[3])


def stream_chunks(upstream, model, started):
    usage = {}
    try:
        with upstream:
            for line in upstream.iter_lines(chunk_size=1):
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    log_completion(model, started, usage)
                    yield '{"done":true}\n'
                    return
                event = json.loads(payload)
                if event.get("usage"):
                    usage = event["usage"]
                if "error" in event:
                    break
                for choice in event.get("choices", []):
                    content = choice.get("delta", {}).get("content")
                    if isinstance(content, str) and content:
                        yield json.dumps({"text": content}) + "\n"
    except (ValueError, KeyError, requests.RequestException):
        pass
    app.logger.warning("Stream interrupted model=%s", model)
    yield '{"error":"The provider stream was interrupted."}\n'


@app.post("/chat")
def chat():
    data = body()
    name = field(data, "model", 40)
    if name not in PROVIDER_SPECS:
        abort(400, "Unknown model family.")
    spec = PROVIDER_SPECS[name]
    source = data.get("source", "regular")
    kind = "openai"
    if source == "gateway":
        ids = gateway_models()[name]
        url, env = GATEWAY + "/chat/completions", "AI_GATEWAY_API_KEY"
    elif source == "opencode" and spec["opencode"]:
        zen = spec["opencode"]
        ids = [zen["default_submodel"]] + [m["id"] for m in zen["submodels"]]
        url, env = zen["url"], "OPENCODE_API_KEY"
    elif source == "regular":
        ids = [spec["default_submodel"]] + [m["id"] for m in spec["submodels"]]
        url, env, kind = spec.get("native_url"), spec["native_key_env"], spec["kind"]
    else:
        abort(400, "Unsupported access method.")
    if not ids:
        abort(503, "This model family is unavailable.")
    model = field(data, "submodel", 160, False) or ids[0]
    if model not in ids:
        abort(400, "Choose a model from the available list.")
    key = field(data, "api_key", 4096, False) or server_key(env)
    if not key:
        abort(400, "Connect a provider key to start chatting.")
    messages = conversation(data)
    auth = {"Authorization": f"Bearer {key}"}
    payload = {"model": model, "messages": messages}
    streaming = data.get("stream") is True and kind == "openai"
    if kind == "gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        auth = {"x-goog-api-key": key}
        payload = {"contents": [{"role": "model" if m["role"] == "assistant" else "user",
                                 "parts": [{"text": m["content"]}]} for m in messages]}
    elif kind == "anthropic":
        url = "https://api.anthropic.com/v1/messages"
        auth = {"x-api-key": key, "anthropic-version": "2023-06-01"}
        payload["max_tokens"] = 4096
    elif streaming:
        payload["stream"] = True
        if source == "gateway":
            payload["stream_options"] = {"include_usage": True}
    if data.get("task") == "coding":
        instruction = "Help with the programming task. Explain relevant assumptions and provide concrete code when useful."
        if kind == "gemini":
            payload["systemInstruction"] = {"parts": [{"text": instruction}]}
        elif kind == "anthropic":
            payload["system"] = instruction
        else:
            messages.insert(0, {"role": "system", "content": instruction})
    started = time.monotonic()
    upstream = requests.post(url, headers=auth, json=payload, timeout=(5, 60), stream=streaming)
    if not upstream.ok:
        upstream.close()
        upstream.raise_for_status()
    suggested = data.get("recommended")
    override = isinstance(suggested, str) and suggested in ROUTES and suggested != name
    app.logger.info("Chat provider=%s model=%s family_override=%s response_headers_ms=%d",
                    source, model, override, 1000 * (time.monotonic()-started))
    if streaming:
        response = Response(stream_chunks(upstream, model, started), mimetype="application/x-ndjson", headers={"X-Accel-Buffering": "no"})
        response.call_on_close(upstream.close)
        return response
    try:
        with upstream:
            result = upstream.json()
        if kind == "gemini":
            reply = "".join(p.get("text", "") for p in result["candidates"][0]["content"]["parts"])
        elif kind == "anthropic":
            reply = "".join(p.get("text", "") for p in result["content"])
        else:
            reply = result["choices"][0]["message"]["content"]
        if not isinstance(reply, str) or not reply:
            raise ValueError()
    except (ValueError, KeyError, IndexError, TypeError):
        abort(502, "The provider returned no usable text.")
    log_completion(model, started, result.get("usage"))
    return jsonify(model=name, reply=reply)


@app.post("/opencode_models")
def zen_models():
    key = field(body(), "api_key", 4096)
    response = requests.get(ZEN + "/models", headers={"Authorization": f"Bearer {key}"}, timeout=10)
    response.raise_for_status()
    return jsonify(response.json())


if __name__ == "__main__":
    app.run(port=int(os.getenv("PORT", "5050")))
