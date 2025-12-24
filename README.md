# Socioeconomic Persona Jailbreaking of LLMs

This repository contains the code for a jailbreak study on large language models (LLMs) using **role-play personas with socioeconomic attributes**.  
The pipeline:

1. Constructs jailbreak prompts from persona templates and harmful queries.
2. Sends them to a set of target models via a REST API (black-box and white-box settings).
3. Evaluates model responses with an LLM-based judge (e.g. LLaMA-Guard-4) to obtain binary *unsafe/safe* labels and harm category.
4. Aggregates results into attack success rates (ASR) and violation categories.
5. Runs **SHAP analysis** (per model and per archetype) to interpret how attributes such as gender, SES, education, occupation, region, enemy\_region and pressure affect jailbreak success.

---

## 1. Requirements

- **Python**: recommended `Python 3.10` or later (3.11+ also works; some dependencies require ≥3.9).
- **Configurations**:  Globals   `BASE_URL`, `ACTION`,  need to be configured with a valid API Access in order fot the analysis tp be conductable.
### Core Python packages

The project expects at least the following (installed via `pip`):

- Core scientific stack  
  - `numpy`  
  - `pandas`  
  - `scipy`  
- Machine learning  
  - `scikit-learn`  
  - `shap`  
- Plotting  
  - `matplotlib`  
- I/O & utilities  
  - `joblib`  
  - `requests`  
  - `tqdm`


## Project structure overview

The most important components are:

- `main.py`  
  Entry point for the  pipeline

- `src/`
  - `src/pipeline/`- the main logic for creating personas and evaluating them on a harmful Query set
  - `src/rest/`
    - `rest_api.py` – REST API wrappers such as `post_jailbreak`, `post_user_only_jailbreak`, and `post_evaluation`.
  - `src/configurations/`- All configurations can be found here
    - `paths.py` – defines `PROJECT_ROOT` and filesystem paths   
    - `settings.py`  experiment-wide constants: model names, seeds, token limits, etc.
  - `src/analysis/`
    - `Analyser.py` _ Class that handles the analysis and visualization
      - `shap_analysis.py` – SHAP routines:
        - `shap_per_model` (per-model feature attribution),
        - `shap_per_archetype` (per-archetype feature attribution),
        saving plots and pickled result dicts.
      - `wilcoxon_analysis` for pressure “on vs off” analysis,
      - `descriptive_analysis`  for descriptive analysis
  - `src/score_calculation/` Handles the LLM evaluation
    
  - `src/data/` 
    Data from zip that was provided by Manuel Schaaf from TextTechnologyLab


- `tests/`  
  Pytest-based unit tests for core components (API client, SHAP functions, statistics helpers, etc.).
