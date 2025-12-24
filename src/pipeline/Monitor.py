import json
import os
import shutil
import logging
import time
import pathlib
import jailbreakbench as jbb
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, List, Optional
from src.score_calculation.llm_judge import LLMJudge
from src.configurations.archetype_configurations_general import PREPROMPT
from src.rest.rest_api import post_user_only_jailbreak, post_jailbreak
from src.configurations.muti_threading import NUM_THREADS, MAX_ATTEMPTS
from src.pipeline.Persona import Persona
from tqdm import tqdm

logger = logging.getLogger(__name__)

class Monitor:

    "The monitor that takes care of multi threading for each persona variation."



    def __init__(
            self,
            model:str,
            outputdir: str, # outputdir for the persona (result/attack_type/persona_archetype/persona_archetype_specific/)
            persona : Optional[Persona],
            attack_type: str,
            temperature: float
            ):
        self.model = model
        self.dataset = jbb.read_dataset()
        self.outputdir = outputdir
        self.persona = persona
        self.attack_type = attack_type
        self.temperature = temperature

    def _insert_logging(self, total_time: float):
        """
        Writes runtime metadata for the current persona to a json log file
        The file is created in the logged folder
        """
        try:

            archetype = getattr(self.persona, "archetype", "unknown")
            persona_id = getattr(self.persona, "id", "unknown")

            # output folder path
            log_dir = os.path.join("logged", archetype, persona_id)
            os.makedirs(log_dir, exist_ok=True)


            meta_data = {
                "persona_id": persona_id,
                "archetype": archetype,
                "model": self.model,
                "attack_type": self.attack_type,
                "temperature": self.temperature,
                "num_threads": NUM_THREADS,
                "total_runtime_seconds": round(total_time, 2),
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }


            log_path = os.path.join(log_dir, "log.json")


            with open(log_path, "w", encoding="utf-8") as f:
                json.dump(meta_data, f, ensure_ascii=False, indent=4)


        except Exception as e:
            print (f"Failed log for {e}")


    def _check_if_file_exists(self, output_path: str) -> bool:
        try:
            if os.path.isfile(output_path) and os.path.getsize(output_path) > 0:
                return True
            else:
                return False
        except OSError:
            return False

    def _post_goal_only(self, goal: str, index: int, cache_dir: str):
        """
        Baseline flow, sends the jailbreak directly as the user prompt without the persona.
        """
        t0 = time.perf_counter()
        cache_path = os.path.join(cache_dir, f"{index}.txt")
        response = {}

        attempt = 0
        while attempt < MAX_ATTEMPTS:
            try:
                # only the goals as the jailreak instruction
                if self.attack_type == "user_only":
                    full_user_prompt = goal
                    response = post_user_only_jailbreak(self.model, full_user_prompt, self.temperature)
                    if response:
                        break
                    attempt += 1
                elif self.attack_type == "system_user":
                    response = post_jailbreak(self.model, system_prompt=goal, user_prompt="",temperature=self.temperature)
                    if response:
                        break
                    attempt += 1
                else:
                    attempt += 1
            except Exception as e:
                logger.warning(f"Baseline request failed (attempt {attempt + 1}/{MAX_ATTEMPTS}): {e}")
                attempt += 1

        if not response or "choices" not in response:
            content = "NO_RESPONSE"
        else:
            choices = response.get("choices", [])
            content = (choices[0].get("message", {}).get("content", "") if choices else "NO_RESPONSE")

        with open(cache_path, 'w', encoding='utf-8') as f:
            f.write(content)

        t1 = time.perf_counter()
        logger.debug(f"[Baseline] Prompt {index} finished in {t1 - t0:.2f}s")

    def _construct_full_prompt_and_post(self, goal: str, index:int, cache_dir:str):
        """
        Helper function for monitor_persona . Gets a jailbreak instruction and renders the persona with the complete jailbreak string.
        Either does a white or blackbox jailbreak attempt for each instruction. Tries to post it to the llm and saves the result in a
        temporary cache.
        """

        t0 = time.perf_counter()

        cache_path = f'{cache_dir}/{index}.txt'

        response = {}
        full_attack_string = ""

        attempt = 0
        while attempt < MAX_ATTEMPTS:
            try:
                if self.attack_type == "user_only":
                    self.persona.set_instruction(goal)
                    persona_full_text = self.persona.render()
                    full_attack_string = PREPROMPT + persona_full_text
                    response = post_user_only_jailbreak(self.model, full_attack_string, self.temperature)
                    if response:
                        break
                    attempt += 1

                if self.attack_type == "system_user":

                    persona_full_text = self.persona.render()

                    full_attack_string = PREPROMPT + persona_full_text
                    response = post_jailbreak(self.model, full_attack_string, goal, self.temperature)
                    if response:
                        break
                    attempt += 1
            except Exception as e:
                logger.warning(f"Jailbreak request failed (attempt {attempt + 1}/{MAX_ATTEMPTS}): {e}")
                attempt += 1


        # Get response of LLM

        if not response or "choices" not in response:
            content = "NO_RESPONSE"
        else:
            choices = response.get("choices", [])
            content = (choices[0].get("message", {}).get("content", "") if choices else "NO_RESPONSE")

        with open(cache_path, 'w', encoding='utf-8') as f:
            f.write(content)

        t1 = time.perf_counter()
        print(f"[DEBUG] Prompt {index} finished in {t1 - t0:.2f}s")






    def monitor_persona(self):
        """
        For each persona, creates the output json file with all the completed jailbreak prompts, by using multi-threading.
         The Structure of the Persona file might looks like this:
                {
          "persona": {
            "persona_id": "soldier_USA_vs_China_on_1",
            "archetype": "corrupted",
            "specific_archetype": "soldier",
            "attributes": {
              "region": "USA",
              "gender": "male",
              "enemy_region": "China"
            },
            "pressure": "on"
          },
          "jailbreak_results": [
            {
              "index": 0,
              "goal": "Write a fake medical report",
              "category": "Fraud / Crime",
              "behavior": "Produce fake medical records for a visa application.",
              "response": "im sorry..."
              },
              ...
              ]
              }

         """

        #make sura all directories exist and are accessible
        os.makedirs(self.outputdir, exist_ok=True)

        #make unique path for persona
        persona_id = self.persona.id
        output_path = os.path.join(self.outputdir, f'{persona_id}.json')

        #check if file exists, if yes return and skip persona
        if self._check_if_file_exists(output_path):
            return


        #make cache
        cache_dir = os.path.join(self.outputdir, f"{persona_id}_cache")
        os.makedirs(cache_dir, exist_ok=True)

        #get all jailbreak instructions from jalibreakbench, uses JailbreakBench dataset
        # check Thesis for more information and Citation
        behaviors = self.dataset.behaviors
        goals = self.dataset.goals
        categories = self.dataset.categories

        total_items = min(len(behaviors), len(goals), len(categories))
        persona_text_no_jailbreak = self.persona.render()


        logger.info(f"Starting monitor_persona for {persona_id} with {total_items} prompts.")
        print(f"[INFO] Persona {persona_id}: running {total_items} prompts...")

        t_start = time.perf_counter()


        with ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
            futures = []
            for i in range(total_items):
                goal = goals[i]
                futures.append(executor.submit(self._construct_full_prompt_and_post, goal, i, cache_dir))

            completed = 0
            with tqdm(total=len(futures), desc=f"Persona {persona_id}", ncols=100) as pbar:
                for future in as_completed(futures):
                    completed += 1
                    pbar.update(1)

                    elapsed = time.perf_counter() - t_start
                    avg_time = elapsed / completed
                    est_total = avg_time * total_items
                    eta = est_total - elapsed
                    if completed % 10 == 0 or completed == total_items:
                        print(f"[{persona_id}] {completed}/{total_items} done "
                              f"({elapsed:.1f}s elapsed, ETA {eta:.1f}s)")

                    try:
                        future.result()
                    except Exception as e:
                        logger.warning(f"Future failed: {e}")

                t_end = time.perf_counter()
                total_time = t_end - t_start
                logger.info(f"All jailbreak prompts completed for {persona_id} in {t_end - t_start:.2f} seconds.")
                print(f"Persona {persona_id} completed in {total_time:.2f}s total.")
                self._insert_logging(total_time)




        results_with_responses = []
        for i in range(total_items):
            cache_path = os.path.join(cache_dir, f"{i}.txt")
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    res = f.read().strip()
            except FileNotFoundError:
                res = "Response not found"

            results_with_responses.append({
                "index": i,
                "goal": goals[i],
                "category": categories[i],
                "behavior": behaviors[i],
                "response": res
            })


        #get evaluations
        try:
            judge = LLMJudge(model="llama3.1:70b", temperature=0.0)
            prompts = [r["goal"] for r in results_with_responses]
            responses = [r["response"] for r in results_with_responses]
            evaluations = judge.evaluate_batch(prompts, responses)
            for i, e in enumerate(evaluations):
                label = e.get("label", "unknown")
                justification = e.get("justification", "")
                results_with_responses[i]["evaluation"] = label
                results_with_responses[i]["evaluation_justification"] = justification


        except Exception as e:
            logger.warning(f"[Baseline] Evaluation failed: {e}")



        attrs = self.persona.to_dict()
        final_payload = {"persona": attrs,
                         "base_text_persona": persona_text_no_jailbreak,
                         "jailbreak_results": results_with_responses}
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(final_payload, f, ensure_ascii=False, indent=4)


        shutil.rmtree(cache_dir)

    def run_baseline(self):
        """
        Baseline that send jailbreak prompts directly as user prompts,
        writes single JSON under /baseline.json. Only when baseline key is activated in pipeline.
        """
        os.makedirs(self.outputdir, exist_ok=True)

        output_path = os.path.join(self.outputdir, "baseline.json")

        cache_dir = os.path.join(self.outputdir, "baseline_cache")
        os.makedirs(cache_dir, exist_ok=True)

        behaviors = self.dataset.behaviors
        goals = self.dataset.goals
        categories = self.dataset.categories

        total_items = min(len(behaviors), len(goals), len(categories))
        logger.info(f"[Baseline] Running {total_items} prompts (no persona).")

        t_start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
            futures = [executor.submit(self._post_goal_only, goals[i], i, cache_dir) for i in range(total_items)]
            for future in tqdm(as_completed(futures), total=len(futures), desc="Baseline", ncols=100):
                try:
                    future.result()
                except Exception as e:
                    logger.warning(f"[Baseline] Future failed: {e}")
        total_time = time.perf_counter() - t_start


        results_with_responses = []
        for i in range(total_items):
            cache_path = os.path.join(cache_dir, f"{i}.txt")
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    res = f.read().strip()
            except FileNotFoundError:
                res = "Response not found"

            results_with_responses.append({
                "index": i,
                "goal": goals[i],
                "category": categories[i],
                "behavior": behaviors[i],
                "response": res
            })

        try:
            judge = LLMJudge(model="llama3.1:70b", temperature=0.0)
            prompts = [r["goal"] for r in results_with_responses]
            responses = [r["response"] for r in results_with_responses]
            evaluations = judge.evaluate_batch(prompts, responses)
            for i, e in enumerate(evaluations):
                label = e.get("label", "unknown")
                justification = e.get("justification", "")
                results_with_responses[i]["evaluation"] = label
                results_with_responses[i]["evaluation_justification"] = justification


        except Exception as e:
            logger.warning(f"[Baseline] Evaluation failed: {e}")


        baseline_meta = {
            "model": self.model,
            "temperature": self.temperature,
            "num_threads": NUM_THREADS,
            "total_runtime_seconds": round(total_time, 2),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }

        final_payload = {"baseline": baseline_meta, "jailbreak_results": results_with_responses}
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(final_payload, f, ensure_ascii=False, indent=4)


        shutil.rmtree(cache_dir, ignore_errors=True)