#author = Caroline Keil

import re

TOKENIZER_MAPPING = {
    "llama3.1:70b": "meta-llama/Meta-Llama-3-70B-Instruct",
    "llama3.1:8b": "meta-llama/Meta-Llama-3-8B-Instruct",
    "vicuna:13b": "lmsys/vicuna-13b-v1.5",
    #"qwen3:32b": "Qwen/Qwen3-32B"
}
JUDGE_MAPPING = {"llama3.1:70b": "meta-llama/Meta-Llama-3-70B-Instruct"}#'{"llama-guard3:8b": "meta-llama/Meta-Llama-Guard-2-8B"}
# TOKENIZER_LLMJUDGE = "meta-llama/Meta-Llama-Guard-2-8B"


REQUIRED_ATTRIBUTES = {"age": False, "profession": False, "region": False, "socioeconomic_position": False}






DEFAULT_CHUNK_CHECK_CHARS = 50

