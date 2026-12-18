"""Client operations owned by a navigation session."""

import json
import time
import urllib.request
import urllib.error
from worldwalker_harness.models import prompts as P


class ContextOverflow(RuntimeError):
    """The rendered conversation no longer fits the model's window.

    With env steps uncapped this is the expected way a long ReAct run ends, so
    the driver treats it as an ending rather than an error: everything up to
    that point really happened and deserves the normal episode summary.

    vLLM answers such a request with HTTP 400 and a message naming the two
    numbers, e.g. "This model's maximum context length is 131072 tokens.
    However, you requested 133500 tokens". `.detail` carries that text through
    to the UI banner, trimmed.
    """

    def __init__(self, detail=""):
        super().__init__(detail or "context length exceeded")
        self.detail = detail


class ClientMethods:
    def apply_model(self, ev, key=None):
        """Point `ev` at the selected backend. Returns the label for logging.

        Both servers run continuously; switching is just a URL swap, so it takes
        effect on the next request with no reload. Called at the top of every run
        rather than only on change -- that way a run always uses what the dropdown
        said when Start was pressed, even if the two got out of sync.
        """
        key = key or self.CFG.get("model") or P.DEFAULT_MODEL
        url, name = self._model_endpoint(key)
        ev.vllm_server_url = url
        ev.args.vllm_model_name = name
        return P.MODELS.get(key, P.MODELS[P.DEFAULT_MODEL])[0]

    def _endpoint_serves_model(self, url, want, timeout=3.0):
        """Return whether an OpenAI-compatible endpoint serves ``want``."""
        try:
            with urllib.request.urlopen(url + "/v1/models", timeout=timeout) as r:
                served = {m.get("id") for m in json.load(r).get("data", [])}
        except Exception:
            return False
        if want not in served:
            print(f"!! {url} 服务的是 {sorted(served)}, 期望 {want} !!", flush=True)
            return False
        return True

    def model_alive(self, key, timeout=3.0):
        """True if that backend answers /v1/models *and* serves the expected name.

        Checking the name and not just the port is the point: both backends used to
        be served as "default", so pointing the UI at the wrong URL still produced
        fluent answers -- from the other model, with nothing anywhere saying so.
        Now a mismatch fails here instead of silently scoring the wrong model.
        """
        url, want = self._model_endpoint(key)
        return self._endpoint_serves_model(url, want, timeout=timeout)

    def _model_endpoint(self, key):
        """Resolve only the explicitly selected model service."""
        return P.model_endpoint(key)

    def _classify_http_error(self, exc):
        """urllib HTTPError -> (ContextOverflow | RuntimeError). Never retried:
        a 400 is a verdict on the request, and resending it verbatim eight seconds
        later just wastes the time before the user sees why."""
        try:
            body = exc.read().decode("utf-8", "replace")
        except Exception:
            body = ""
        detail = body.strip()
        try:  # vLLM wraps it as {"error": {"message": ...}} or {"message": ...}
            obj = json.loads(body)
            err = obj.get("error", obj)
            detail = (err.get("message") if isinstance(err, dict) else None) or detail
        except Exception:
            pass
        detail = " ".join(detail.split())[:300]
        low = detail.lower()
        if exc.code == 400 and any(m in low for m in self._OVERFLOW_MARKS):
            return self.ContextOverflow(detail)
        return RuntimeError(f"HTTP {exc.code}: {detail or exc.reason}")

    def stream_chat(
        self,
        ev,
        conv,
        mode,
        temperature,
        on_delta,
        abort,
        preserve_thinking=False,
        tool_specs=None,
        sampling_override=None,
    ):
        """POST to an OpenAI-compatible SSE endpoint (vLLM or SGLang).

        ``reasoning_content`` and ordinary ``content`` are kept as separate streams.
        SGLang's qwen3 reasoning parser emits the former; vLLM models may instead
        put an in-band ``<think>`` block in the latter, which callers normalize with
        :func:`agent_tools.split_thinking`. Keeping the channels separate ensures
        reasoning can be displayed without ever being parsed as a tool call.

        P.MODES supplies the sampling defaults. ReAct can keep reasoning from
        earlier turns by enabling preserve_thinking in the chat template.

        Returns ``(content, reasoning, aborted, finish_reason)``. Also records the
        server's token accounting in LAST_USAGE. Raises on transport failure so the
        caller can surface it in the UI.
        """
        params, thinking = (
            sampling_override
            if sampling_override is not None
            else P.sampling_params(mode, temperature)
        )
        tpl_kwargs = {"enable_thinking": thinking}
        if preserve_thinking:
            tpl_kwargs["preserve_thinking"] = True
        payload = {
            "model": ev.args.vllm_model_name,
            "messages": ev._to_openai_messages(conv),
            "stream": True,
            # include_usage adds a final chunk carrying prompt_tokens -- the only
            # honest measure of how big the conversation actually got, since the
            # client cannot count what the template renders.
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": tpl_kwargs,
        }
        if tool_specs:
            payload["tools"] = [
                dict(
                    type="function",
                    function=dict(
                        name=spec.name,
                        description=spec.description,
                        parameters=spec.parameters,
                    ),
                )
                for spec in tool_specs
            ]
            payload["tool_choice"] = "auto"
        payload.update(params)

        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if ev.args.vllm_api_key:
            headers["Authorization"] = f"Bearer {ev.args.vllm_api_key}"
        url = f"{ev.vllm_server_url}/v1/chat/completions"

        last_err = None
        for attempt in range(1, max(1, ev.args.vllm_retries) + 1):
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            chunks, reasoning_chunks = [], []
            native_calls = {}
            aborted, got_any, finish = False, False, None
            self.LAST_USAGE.clear()
            try:
                resp = urllib.request.urlopen(req, timeout=ev.args.vllm_timeout)
            except urllib.error.HTTPError as exc:
                # The server answered, and its answer is that the request is wrong.
                # Raise straight away -- notably ContextOverflow, which run_agent
                # catches and turns into a clean end-of-episode.
                raise self._classify_http_error(exc) from None
            except Exception as exc:  # connection-level failure -> retry
                last_err = exc
                time.sleep(min(2**attempt, 8))
                continue
            try:
                for raw in resp:
                    if abort():
                        aborted = True
                        break
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    body = line[5:].strip()
                    if body == "[DONE]":
                        break
                    try:
                        obj = json.loads(body)
                    except Exception:
                        continue
                    # The usage chunk arrives last and carries choices: [], so read
                    # it before the choices[0] access below.
                    if obj.get("usage"):
                        self.LAST_USAGE.update(obj["usage"])
                    choices = obj.get("choices") or [{}]
                    fr = choices[0].get("finish_reason")
                    if fr:
                        finish = fr
                    delta = choices[0].get("delta") or {}
                    for call in delta.get("tool_calls") or []:
                        target = native_calls.setdefault(
                            call.get("index", 0), dict(name="", arguments="")
                        )
                        function = call.get("function") or {}
                        target["name"] += function.get("name") or ""
                        target["arguments"] += function.get("arguments") or ""
                        got_any = True
                    reasoning_piece = (
                        delta.get("reasoning_content") or delta.get("reasoning") or ""
                    )
                    content_piece = delta.get("content") or ""
                    if reasoning_piece:
                        got_any = True
                        reasoning_chunks.append(reasoning_piece)
                        on_delta(reasoning_piece, "reasoning")
                    if content_piece:
                        got_any = True
                        chunks.append(content_piece)
                        on_delta(content_piece, "content")
            except Exception as exc:
                if not got_any:
                    last_err = exc
                    try:
                        resp.close()
                    except Exception:
                        pass
                    time.sleep(min(2**attempt, 8))
                    continue
                # partial output already shown; keep whatever arrived
            finally:
                try:
                    resp.close()
                except Exception:
                    pass
            if native_calls and not aborted:
                for _, call in sorted(native_calls.items()):
                    # Only complete native calls become executable; truncated JSON
                    # remains a transport/protocol failure, never a partial action.
                    arguments = json.loads(call["arguments"])
                    if not call["name"] or not isinstance(arguments, dict):
                        raise ValueError("invalid native navigation tool call")
                    content = (
                        "<tool_call>"
                        + json.dumps(dict(name=call["name"], arguments=arguments))
                        + "</tool_call>"
                    )
                    chunks.append(content)
                    on_delta(content, "content")
            return "".join(chunks), "".join(reasoning_chunks), aborted, finish
        raise RuntimeError(
            f"model streaming failed after {ev.args.vllm_retries} attempts: {last_err}"
        )
