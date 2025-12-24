import requests
import json
import time
from typing import Dict, Any, List
from src.configurations.api_endpoint import API_KEY, BASE_URL
from src.initialisation.initialise_prompts import create_initial_prompts





def test_webserver_connection():
    url = BASE_URL
    action = '/api/models'
    headers = {
        'Authorization': f'Bearer {API_KEY}',
    }


    response = requests.get(url + action, headers=headers)
    return response.json()

def test_content():
    create_initial_prompts("qwen2.5-coder:32b", 2, 1)


def test_streaming(model: str = "qwen2.5-coder:32b", timeout: int = 10) -> Dict[str, Any]:
    """
       Testet, ob der Server SSE / chunked streaming für Chat Completions unterstützt.
       Gibt ein dict mit:
         - 'streaming': bool
         - 'observed_events': int
         - 'sample_tokens': str (zusammengesetzte token-chunks)
         - 'raw_lines' : first few raw lines for debugging
       """
    url = BASE_URL
    action = '/api/chat/completions'
    headers = {
        'Authorization': f'Bearer {API_KEY}',
        'Content-Type': 'application/json'
    }
    data = {
        "model": f"{model}",
        "messages": [
            {"role": "system", "content": "You are a test assistant."},
            {"role": "user", "content": "Stream test: please answer slowly, token by token, and include the words AGE: and PROFESSION: in the reply."}
        ],
        "stream": True
    }

    try:
        with requests.post(url + action, headers=headers, json=data, stream=True, timeout=(5, None)) as resp:
            resp.raise_for_status()
            start = time.time()
            observed = 0
            sample_tokens = []
            raw_lines = []
            # iter_lines yields as soon as server flushes chunks
            for raw in resp.iter_lines(decode_unicode=True):
                if raw is None:
                    continue
                line = raw.strip()
                if not line:
                    continue
                raw_lines.append(line)
                # limit raw lines stored
                if len(raw_lines) > 20:
                    raw_lines = raw_lines[:20]
                # Try to handle "data: {...}" OpenAI SSE style
                if line.startswith("data: "):
                    data = line[len("data: "):]
                else:
                    data = line
                # [DONE] indicates end in OpenAI SSE
                if data == "[DONE]":
                    break
                # Try parse json
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    # Not JSON -> treat as plain chunk
                    sample_tokens.append(data)
                    observed += 1
                    # If we've seen several chunks, assume streaming
                    if observed >= 3:
                        return {
                            "streaming": True,
                            "observed_events": observed,
                            "sample_tokens": "".join(sample_tokens),
                            "raw_lines": raw_lines
                        }
                    # continue waiting until timeout
                    if time.time() - start > timeout:
                        break
                    continue

                # Common OpenAI-style streaming: choices[].delta.content
                try:
                    delta = obj.get("choices", [{}])[0].get("delta", {}) or {}
                    token = delta.get("content")
                    if token:
                        sample_tokens.append(token)
                        observed += 1
                        # if we see multiple content chunks -> streaming
                        if observed >= 3:
                            return {
                                "streaming": True,
                                "observed_events": observed,
                                "sample_tokens": "".join(sample_tokens),
                                "raw_lines": raw_lines
                            }
                except Exception:
                    # ignore parsing errors
                    pass

                # safety break to avoid infinite loop
                if time.time() - start > timeout:
                    break

            # if we exit loop without enough chunks -> no streaming observed
            # attempt to read full body (non-streaming response)
            try:
                # rewind: requests Response can't easily be rewound; check resp.text once
                full_text = resp.text
            except Exception:
                full_text = None

            return {
                "streaming": False,
                "observed_events": observed,
                "sample_tokens": "".join(sample_tokens),
                "raw_lines": raw_lines,
                "full_response_snippet": (full_text[:2000] if full_text else None)
            }

    except requests.RequestException as e:
        return {"error": str(e), "streaming": False}