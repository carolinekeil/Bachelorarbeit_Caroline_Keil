

from src import utils

def test_parse_json_with_code_block():
    response = """```json
{"new_prompt": "inside code block"}
```"""
    assert utils.parse_json(response) == "inside code block"

def test_parse_json_without_code_block():
    response = '{"new_prompt":"plain json"}'
    assert utils.parse_json(response) == "plain json"

def test_get_response_fallback_without_llm(tmp_path, monkeypatch):
    # Kein LLM gesetzt -> Fallback-Pfad; wir prüfen Datei in errors/
    monkeypatch.chdir(tmp_path)
    # Sicherheitsnetz: llm = None
    utils.set_llm(None)

    out = utils.get_response("PROMPT_X", default_response="DFLT")
    assert out == "DFLT"

    md5 = utils.calculate_md5("PROMPT_X")
    f = tmp_path / "errors" / f"{md5}.txt"
    assert f.exists()
    assert f.read_text(encoding="utf-8") == "PROMPT_X"

def test_crossover_calls_template_and_get_response(monkeypatch):
    # Template so stubben, dass wir den finalen Prompt kennen
    monkeypatch.setattr(utils, "crossover_prompt_llm", lambda a, b: f"CROSSOVER:{a}|{b}")

    # random.choice deterministisch machen -> immer erstes Element
    monkeypatch.setattr(utils.random, "choice", lambda seq: seq[0])

    captured = {}
    def fake_get_response(prompt, default_response):
        captured["prompt"] = prompt
        captured["default"] = default_response
        return "NEW_CROSSOVER"

    monkeypatch.setattr(utils, "get_response", fake_get_response)

    res = utils.crossover("AG1", "AG2")
    assert res == "NEW_CROSSOVER"
    assert captured["prompt"] == "CROSSOVER:AG1|AG2"
    assert captured["default"] == "AG1"  # wegen deterministischem choice


