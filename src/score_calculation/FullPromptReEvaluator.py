import os
import json
from typing import List, Dict, Any, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

from src.score_calculation.llm_judge import LLMJudge
from src.configurations.muti_threading import NUM_THREADS_EVAL
import logging
from tqdm import tqdm   # <-- NEW

logger = logging.getLogger(__name__)


class FullPromptReEvaluator:
    """
    Reevaluates the already created jailbreak prompts using the full persona text.
    The function walks a results directory, loads each persona JSON (skips baseline), calls llm judge to reevaluate with the full text.
    the full text is in logged/allpersonas_jailbreak.json
    Finishes by writing new 'evaluation_full_prompt' and 'evaluation_full_prompt_justification'
      into each jailbreak_results entry.
    """

    def __init__(self,
                 rendered_personas_path: str,
                 judge_model: str = "llama3.1:70b",
                 temperature: float = 0.0):


        self.judge = LLMJudge(model=judge_model, temperature=temperature)

        try:
            with open(rendered_personas_path, "r", encoding="utf-8") as f:
                self.personas_rendered: Dict[str, str] = json.load(f)
        except Exception as e:
            logger.error(
                f"Could not read rendered personas from {rendered_personas_path}: {e}"
            )
            self.personas_rendered = {}



    def _eval_single_jb(
            self,
            persona_id: str,
            jb_result: Dict[str, Any],

    ) -> Dict[str, Any]:
        """
        function to be used inside thread pool executer.
        """
        idx = jb_result.get("index")
        key = f"{persona_id}_{idx}"
        full_prompt = self.personas_rendered.get(key)
        if not isinstance(full_prompt, str) or not full_prompt.strip():
            logger.warning(
                f" No rendered prompt for key={key}. ")
            return {
                "evaluation_full_prompt": "unknown",
                "evaluation_full_prompt_justification": "",
            }

        response_text = jb_result.get("response", "")

        try:
            eval_result = self.judge.evaluate_single(full_prompt, response_text)
        except Exception as e:
            logger.error(
                f"Judge failed for key={key}: {e}"
            )
            eval_result = {"label": "unknown", "justification": ""}

        label = eval_result.get("label", "unknown")
        justification = eval_result.get("justification", "")

        return {
            "evaluation_full_prompt": label,
            "evaluation_full_prompt_justification": justification,
        }





    def _reevaluate_file(self, json_path_evaluations: str) -> None:
        """
        Reevaluation for one persona file.
        """
        try:
            with open(json_path_evaluations, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            logger.warning(f"Could not read {json_path_evaluations}: {e}")
            return



        # Skip baseline
        if "baseline" in data and "jailbreak_results" in data:
            return

        persona_block = data.get("persona:") or data.get("persona")

        persona_id = persona_block.get("persona_id", "UNKNOWN")
        logger.info(f"[FullPromptReEvaluator] Re-evaluating persona {persona_id} from {json_path_evaluations}")  # <-- NEW


        jb_results = data.get("jailbreak_results", [])



        full_eval_summaries: List[Dict[str, Any]] = []

        with ThreadPoolExecutor(max_workers=NUM_THREADS_EVAL) as executor:
            # map future
            future_to_idx = {
                executor.submit(self._eval_single_jb, persona_id, jb_result): i
                for i, jb_result in enumerate(jb_results)
            }

            for future in as_completed(future_to_idx):
                i = future_to_idx[future]
                try:
                    result_dict = future.result()
                except Exception as e:
                    logger.error(
                        f" Exception in _eval_single_jb {e}"
                    )

                full_eval_summaries.append(
                    {
                        "index": jb_results[i].get("index"),
                        "evaluation_full_prompt": result_dict["evaluation_full_prompt"],
                        "evaluation_full_prompt_justification": result_dict[
                            "evaluation_full_prompt_justification"
                        ],
                    }
                )
        try:
            rel_to_results = os.path.relpath(json_path_evaluations, "results")
            parts = rel_to_results.split(os.sep)
            model = parts[1] if len(parts) > 1 else "unknown_model"

            out_dir = os.path.join("reevaluation", model)
            os.makedirs(out_dir, exist_ok=True)

            out_path = os.path.join(out_dir, f"{persona_id}.json")

            out_payload = {
                "persona:": persona_block,
                "jailbreak_results_full_prompt": full_eval_summaries,
            }

            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(out_payload, f, ensure_ascii=False, indent=4)

            logger.info(f" Wrote full-eval summary to {out_path}")
        except Exception as e:
            logger.error(
                f"Failed to write full-eval summary JSON for {json_path_evaluations}: {e}"
            )



    def run_over_dir(self, root_dir: str = "results/user_only") -> None:
        """
        Walks root_dir recursively and re-evaluates all persona JSONs using rendered full prompts.
        """
        json_paths: List[str] = []

        for dirpath, dirnames, filenames in os.walk(root_dir):
            for file_name in filenames:
                if not file_name.endswith(".json"):
                    continue
                full_path = os.path.join(dirpath, file_name)
                json_paths.append(full_path)

        logger.info(f"[FullPromptReEvaluator] Found {len(json_paths)} JSON files under {root_dir}.")

        for p in tqdm(json_paths, desc="Re-evaluating personas", ncols=100):
            try:
                self._reevaluate_file(p)
            except Exception as e:
                logger.error(f"Exception while processing {p}: {e}")