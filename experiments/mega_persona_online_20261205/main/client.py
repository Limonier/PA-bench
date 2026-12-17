"""Direct TLS to fixed SII endpoints. No system proxies, redirects or fallback."""
import http.client
import json
import os
import time
from pathlib import Path
from .tailnet import TailscaleHTTPSConnection

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "events": ("Qwen3.8-27B", "cqhbod8bjjjbcoakk8pmeebgkaq9akcq", "SII_QWEN_KEY"),
    "profile": ("Qwen3.8-27B", "cqhbod8bjjjbcoakk8pmeebgkaq9akcq", "SII_QWEN_KEY"),
    "answer": ("Nex-N2.6-W8A8", "8bjahbmodog5ce5kj99k8koqm9hcg9kc", "SII_NEX_KEY"),
}

def messages(role, data, format_variant=0):
    layouts = ({}, {"indent":2}, {"sort_keys":True}, {"separators":(",",":")})
    layout = layouts[format_variant % len(layouts)]
    content = json.dumps(data, ensure_ascii=False, **layout)
    if role == "answer" and format_variant >= 4:
        content = "\n\n".join(f"{key}:\n{json.dumps(value, ensure_ascii=False, indent=2 if format_variant == 5 else None)}" for key, value in data.items())
    return [{"role":"system", "content":(ROOT/"prompts"/(role+".md")).read_text(encoding="utf8")},
            {"role":"user", "content":content}]

class Client:
    def __init__(self):
        self.calls = []

    def __call__(self, role, data, temperature=0, format_variant=0, timeout=300, context=None, answer_effort="medium"):
        started = time.monotonic()
        model, prefix, credential = MODELS[role]
        medium = role == "answer" and answer_effort == "medium"
        body = dict(model=model, messages=messages(role,data,format_variant), temperature=temperature,
                    stream=True, stream_options={"include_usage":True}, chat_template_kwargs={"enable_thinking":medium})
        if medium:
            body["reasoning_effort"] = "medium"
        conn = TailscaleHTTPSConnection(prefix+".openapi-sj.sii.edu.cn", timeout=timeout)
        info = dict(role=role, model=model, format_variant=format_variant, timeout=timeout, context=context,
                    answer_effort=answer_effort if role=="answer" else None)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(body).encode(),
                         {"Content-Type":"application/json","Authorization":"Bearer "+os.environ[credential]})
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"{role}: HTTP {response.status}")
            chunks, usage, finish, done = [], None, None, False
            last_content = time.monotonic()
            for line in response:
                if time.monotonic() - last_content > timeout:
                    raise TimeoutError(f"no model output for {timeout} seconds")
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    done = True
                    break
                packet = json.loads(payload)
                if packet.get("error"):
                    raise RuntimeError(f"{role}: upstream stream error")
                if packet.get("usage"):
                    usage = packet["usage"]
                for choice in packet.get("choices",[])[:1]:
                    if choice.get("delta", {}).get("content") or choice.get("delta", {}).get("reasoning_content"):
                        last_content = time.monotonic()
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
                    chunks.append(choice.get("delta",{}).get("content") or "")
            content = "".join(chunks).strip()
            import uuid, re
            folder = ROOT/"runs"/"raw-responses"
            folder.mkdir(exist_ok=True,parents=True)
            raw = folder/(role+"-"+uuid.uuid4().hex+".txt")
            raw.write_text(content,encoding="utf8")
            info.update(usage=usage, finish=finish, raw_response=raw.name)
            if not done or finish != "stop":
                raise ValueError(f"{role}: incomplete output")
            fenced = re.fullmatch(r"`{3}(?:json)?\s*(.*?)\s*`{3}",content,re.S|re.I)
            if content.startswith("```") and not fenced:
                return json.loads(content.split("\n",1)[1].split("```",1)[0].strip())
            try:
                return json.loads(fenced[1] if fenced else content)
            except json.JSONDecodeError:
                value = fenced[1] if fenced else content
                try:
                    obj, end = json.JSONDecoder().raw_decode(value)
                    if not value[end:].strip().strip("`").strip():
                        return obj
                except json.JSONDecodeError:
                    pass
                return json.loads(value+"}")
        except Exception as exc:
            info.update(error=type(exc).__name__, detail=str(exc)[:300])
            raise
        finally:
            info["elapsed_seconds"] = time.monotonic()-started
            self.calls.append(info)
            conn.close()
