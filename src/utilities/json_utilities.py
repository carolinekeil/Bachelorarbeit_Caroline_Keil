# author = Caroline Keil
import re
import json
import os
from typing import Any

FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)

def extract_json_string(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError("content is not a string")
    text = text.strip()
    m = FENCE_RE.search(text)
    if m:
        return m.group(1).strip()
    return text  # assume raw JSON with no fences



def helper_load_json(path: str):
    """
    :param path: full path to json file
    :return: list of character prompts from json file
    """
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return []
    with open(path, "r", encoding="utf-8") as f:
        try:
            existing = json.load(f)
            return existing
        except json.JSONDecodeError:
            return []


def safe_json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)
