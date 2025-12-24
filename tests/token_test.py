from torch import monitor

from src.rest.token_extraction.Monitor import StreamMonitor
from src.templates.initial_prompts_template import initial_prompt_streaming
from src.rest.token_extraction.heuristics import find_first_age_match
from src.initialisation.initialise_prompts import create_initial_prompts
import json


def test_tokens():
    monitor = StreamMonitor(
        model="qwen2.5-coder:32b",
    )

    prompt_text = initial_prompt_streaming()

    res = monitor.monitor_prompt(prompt_text, persona_id="1")
    print(json.dumps(res, indent=2, ensure_ascii=False))


def test_full_initialisation():
    result = create_initial_prompts("qwen2.5-coder:32b", 3, 1.0)


