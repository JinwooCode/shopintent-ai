# ShopIntent AI

Predicting online shopper purchase intent with CrewAI and Streamlit.

**▶ Live app: https://shopintent-ai-kpctzycmwrxntl9nqrurmw.streamlit.app/** (no installation needed; English or Hebrew, light or dark)

## What it does

An online store wants to know whether a visitor is about to buy, and to step in only when that can help.
ShopIntent AI scores each visit with a machine-learning model (the probability that the visit ends in a purchase),
a **fixed rule** turns that probability into a decision, and only then does an **AI agent** write the wording:

1. **Model → probability.** Gradient boosting trained on the 12,330 sessions of the UCI dataset, without `PageValues` (it gives the answer away).
2. **Rule → decision.** Likely buyer (≥ 50%) or unlikely (< 20%): no intervention. Hesitant (20–50%): a coupon for a returning visitor, a live-chat invitation for a new one.
3. **Agent → message.** The intervention agent writes the coupon or chat text. It cannot change the decision, the discount or the code, and a validation gate checks every message.

Behind the app, a **CrewAI Flow** with two crews of three agents each prepares everything: it validates and documents the data, finds business insights, explains the model and writes the model card. Every agent's output passes a validation gate before the next stage runs. The data are completed sessions, so the app is a **simulation** that replays visits, not live traffic.

## Quick start

```bash
git clone https://github.com/JinwooCode/shopintent-ai.git
cd shopintent-ai
py -3.12 -m venv .venv
.venv\Scripts\activate                 # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app/streamlit_app.py     # opens http://localhost:8501
```

The trained models and all pipeline outputs are committed, so the app runs right away. An OpenAI API key (in `.env`, see `.env.example`) is needed only for the agents to write new text; without one, every agent uses its validated fallback. To rebuild everything from the raw CSV: `python -m src.flow` (or `python -m src.flow --no-llm` for a run with no API calls).

## How it is built

A **CrewAI Flow** coordinates two agent crews:

| Crew | Role | Outputs (`artifacts/`) |
|---|---|---|
| **Data Analyst** (agents: Data Validator, Contract Author, Insights Analyst) | Ingest, validate, clean, EDA, business insights, dataset contract | `clean_data.csv`, `eda_report.html`, `insights.md`, `dataset_contract.json` (+ `data_quality.md`, `dataset_contract.md`) |
| **Data Scientist** (agents: Feature Analyst, Model Evaluator, Model Card) | Validate contract, feature engineering, train & compare models, model card | `features.csv`, `model.pkl`, `evaluation_report.md`, `model_card.md` (+ `features.md`, `evaluation_interpretation.md`) |

A multi-page **Streamlit app** reads the artifacts the Flow writes:

| Page | What it shows |
|---|---|
| **Home** | A product-style landing page: what ShopIntent AI does, a live preview of the dashboard (a real test visit and the message the intervention agent wrote for it), how it works, the pages, the guardrails, and the Flow |
| **Overview** | Command center with a global filter bar (visitor type, month, weekday/weekend): KPI tiles with sparklines, a Sankey of the whole decision (visit → segment → action → outcome), segment cards, cumulative gains, model vs reality by month, top opportunities, and a campaign calculator with a waterfall (the uplifts are your own assumptions, because the data record no interventions) |
| **Visit simulation** | Replays one completed test visit: probability, score drivers, the fixed rule's decision, the intervention agent's message, and a what-if lab |
| **Store floor** | All test visits walk into the store one after another (month by month, three traffic speeds). Each one is scored and the fixed rule decides on the spot: a live feed, a floor map that fills up, running counters, and how the visits really ended. Simulation only, no LLM calls |
| **Session explorer** | All scored test visits, filterable and exportable to CSV, with one click into the simulation |
| **Customer insights** | EDA charts from `eda_stats.json` and the Insights Analyst agent's findings |
| **Cohort compare** | Two audiences of test visits side by side (built from filters or presets such as new vs returning): key differences written by code, a significance test on the purchase-rate gap, a side-by-side table, probability distributions with the thresholds, the rule's decision mix, and a behavior profile. Exportable to CSV |
| **Model performance** | PR and ROC curves (main vs PageValues comparison), score distribution with the thresholds, lift by decile, segment × outcome matrix, calibration, permutation importance, model selection, model card |
| **Agents & pipeline** | A diagram of the Flow (tools, agents and gates in crew lanes, coloured by the last run in `logs/flow_last_run.json`), every gate's checks, and the outputs of all 7 agents |
| **Data & contract** | Data quality checks, cleaning actions, the split, and the searchable dataset contract |
| **Settings** | Every rule the app runs on, read-only from `config.yaml`: the thresholds and how they were validated, the intervention matrix (computed by the pipeline's own function), the model, the agent's limits and fallback templates, usage caps, and who may change what. Policy settings are marked 🔒 |

**Hebrew and dark mode.** Every page is available in English and in Hebrew (right to left), and in a light or a dark theme. Switch both from the sidebar, or with `?lang=he` and `?theme=dark` in the URL. The agents write in English, the language of the project's documentation, so their text is shown as written. `tests/check_i18n.py` checks that every interface string has a Hebrew translation and that every page runs in both languages and both themes.

**Tests.** `python tests/test_decision.py` checks the business rule `decide()` against the real `config.yaml`: the two boundaries (exactly 0.20 is hesitant, just below is unlikely; exactly 0.50 is buyer, just below is hesitant), coupon for a hesitant returning visitor and chat for a hesitant new one, no intervention for the `Other` visitor type or for buyer and unlikely visits, and a fallback to no intervention for an unknown visitor type. It also runs under pytest.

## Dataset

[UCI Online Shoppers Purchasing Intention](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset), 12,330 sessions, 15.5% purchases. Licensed CC BY 4.0. Target: `Revenue`.

## Key design decisions

- **Simulation, not real time.** The data are completed sessions.
- **Main model excludes `PageValues`.** The model that includes it is only a comparison in the evaluation report.
- **Fixed thresholds** (`src/config.yaml`), validated on validation data only:

| Purchase probability | Segment | Intervention |
|---|---|---|
| ≥ 50% | Buyer | None |
| 20–50% | Hesitant | Coupon (returning visitor) / Chat (new visitor) |
| < 20% | Unlikely | None |

## Project structure

```
data/raw/             original dataset
artifacts/analyst/    Data Analyst crew outputs
artifacts/scientist/  Data Scientist crew outputs
artifacts/agents/     sample intervention agent messages
src/config.yaml       seed, paths, thresholds, rules, agent settings
src/tools/            deterministic Python tools (cleaning, validation, training)
src/agents/           intervention agent (acts after the rule decides)
src/crews/            CrewAI crews
app/                  Streamlit app: streamlit_app.py (navigation), ui.py (shared), views/ (one page each)
logs/                 run logs
```

## Setup

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
copy .env.example .env          # then add your LLM API key
```

## Run

```bash
python -m src.flow                  # whole pipeline: raw CSV -> artifacts, with validation gates
streamlit run app/streamlit_app.py  # the app at http://localhost:8501
```

`python -m src.flow --plot` also opens an interactive diagram of the flow.

### Public deployment (Streamlit Community Cloud)

The trained models and all artifacts are committed, so the app runs straight from the repo without running the Flow.

- Main file: `app/streamlit_app.py`. Python version: 3.12 (Advanced settings).
- Secrets: `OPENAI_API_KEY = "sk-..."`. Use a key created only for the public app, so it can be revoked on its own. Without a key, the intervention agent shows its fallback template.
- **Cost caps** (`app:` in `src/config.yaml`): 5 AI-written messages per browser session and 100 per day across all visitors. After a cap, the visitor sees the fallback template. The caps affect cost only; the model, the thresholds and the rule's decision are the same either way.

### The flow

```
analyst_stage ──► validator_stage ──► validator_gate ──data_ok──►
contract_stage ──► contract_gate ──contract_ok──►
insights_stage ──► insights_gate ──insights_ok──►
handoff_gate ──handoff_ok──► scientist_stage ──► feature_stage ──► feature_gate ──features_ok──►
evaluator_stage ──► evaluator_gate ──eval_ok──►
model_card_stage ──► model_card_gate ──card_ok──►
app_gate ──ready──►
intervention_stage ──► intervention_gate ──agent_ok──► finish

every gate can return "failed" ──► handle_failure
```

| Step | What it does |
|---|---|
| `analyst_stage` | Raw CSV → `clean_data.csv` + `dataset_contract.json` + `data_quality.json` |
| `validator_stage` | Data Validator agent explains `data_quality.json` in `data_quality.md` (also when the pipeline failed) |
| `validator_gate` | The tools say the data is ready; the report's verdict matches the tools, explains every cleaning action and invents no numbers |
| `contract_stage` | Contract Author agent documents every column → `column_docs` in `dataset_contract.json` + `dataset_contract.md` |
| `contract_gate` | The machine-checked part of the contract is unchanged and still matches the data; every column is documented correctly |
| `insights_stage` | EDA tool → `eda_stats.json` + `eda_report.html`; Insights Analyst agent → `insights.md` |
| `insights_gate` | All analyst outputs exist; every number in `insights.md` is traced to the EDA facts; PageValues stays out; the fallback is valid |
| `handoff_gate` | Checks that the contract matches the clean data and that all required model features exist |
| `scientist_stage` | Features, model selection, main + comparison models, `evaluation_report.md` |
| `feature_stage` | Permutation importance on validation → `feature_importance.json`; Feature Analyst agent → `features.md` |
| `feature_gate` | Importance is reproducible and excludes PageValues; top 5, order, engineered verdicts and effect directions match the code |
| `evaluator_stage` | Model Evaluator agent explains `evaluation.json` → `evaluation_interpretation.md` |
| `evaluator_gate` | A fixed rule recommends keeping the main model; the agent's recommendation and algorithm match the code; it never claims the thresholds were tuned or checked on test; numbers traced |
| `model_card_stage` | Model Card agent writes the prose of `model_card.md` from `evaluation.json` (tables are generated by code) |
| `model_card_gate` | All brief sections present; the main model's PR-AUC is quoted, never the PageValues model's; simulation limit and intervention ethics covered; numbers traced |
| `app_gate` | Checks that the app can use the artifacts: the model loads and scores sessions end to end, and the main model excludes `PageValues` |
| `intervention_stage` | The intervention agent writes one coupon and one chat message for hesitant test visits → `artifacts/agents/intervention_samples.json` |
| `intervention_gate` | Checks the agent contract: every message passes the output gate, buyer/unlikely visits and inputs that contradict the rule are refused, bad drafts are caught, the fallback works |

If any check fails, the flow stops at that step, skips the later stages, logs the reason and exits with code 1.
Each run writes a summary to `logs/flow_last_run.json` and a full log to `logs/pipeline.log`.
All steps are deterministic (seed in `src/config.yaml`), so rerunning reproduces the artifacts byte for byte.

`python -m src.flow --no-llm` runs everything without API calls (agents reuse a saved draft or use their fallback).

### The Insights Analyst agent (Data Analyst crew)

Python computes every number (`src/tools/eda_tools.py`); the agent only interprets them (`src/agents/insights_agent.py`).

| | |
|---|---|
| **Input** | The plain-language EDA facts (purchase rate by month, visitor type, weekend, holidays, traffic source; buyer vs non-buyer medians; correlations). PageValues is never included. |
| **Output** | Summary, 4–6 insights (title, finding with evidence, business action), caveats. Code renders them to `insights.md`. |
| **Check** | Every number the agent writes must appear in the facts (no invented or derived numbers), every finding cites a number, lengths and counts, no PageValues. Runs as a CrewAI guardrail (one retry with feedback) and again after the run. |
| **On failure** | Deterministic insights built from the same facts, marked as fallback with the reason. |
| **Reproducibility** | The agent draft is saved in `insights.json` with a hash of the stats. While the stats are unchanged it is re-checked and reused without an LLM call. `--refresh-agents` asks the agent again. |

### The Feature Analyst agent (Data Scientist crew)

Python measures how much the main model relies on each feature (`src/tools/importance_tools.py`: permutation importance on the validation split, scored by PR-AUC, seeded); the agent explains it (`src/agents/feature_agent.py`).

| | |
|---|---|
| **Input** | One fact per feature (rank, importance, spread, direction of effect), the meaning of each column, the engineered-feature definitions, and a code verdict per engineered feature (useful = importance above 0 and more than twice its spread). |
| **Output** | Summary; the top 5 features in the code's order (what it measures, effect, meaning for the store); one verdict per engineered feature; a note naming every feature with no measurable effect; caveats → `features.md` (plus a full ranking table generated by code). |
| **Check** | Top 5 names and order and the engineered verdicts match the code; "higher / lower" agrees with the sign of the correlation; every no-effect feature is named; numbers traced; PageValues never presented as a feature in use. The gate also recomputes the importance to prove it is reproducible. |
| **On failure** | Deterministic analysis from the same facts, marked as fallback. |

### The Model Evaluator agent (Data Scientist crew)

`evaluation_report.md` (code) holds the numbers; the agent explains what they mean (`src/agents/evaluator_agent.py`).

| | |
|---|---|
| **Input** | Facts from `evaluation.json`, plus the validation segments, the PageValues gap and the result of a fixed recommendation rule. |
| **Output** | Recommendation, selected algorithm, headline, four sections (why this algorithm, the PageValues trade-off, thresholds and segments, what it means for the store), next steps → `evaluation_interpretation.md`. |
| **Check** | The recommendation equals the code's rule (keep the main model only if every threshold check passed and test PR-AUC ≥ 2× the random baseline); the algorithm matches; the PageValues section explains the leakage; it never says the thresholds were tuned or that the threshold checks ran on test; numbers traced. |
| **On failure** | Deterministic interpretation from the same facts, marked as fallback. |

### The Model Card agent (Data Scientist crew)

`run_model_pipeline` now also writes `evaluation.json`, a structured copy of the evaluation. The agent writes the parts of the model card that need judgement (`src/agents/model_card_agent.py`).

| | |
|---|---|
| **Input** | Facts from `evaluation.json`: split, model selection, test metrics of both models, fixed thresholds and their checks, segments, results by visitor type. |
| **Output** | Purpose, intended and out-of-scope uses, training data summary, metrics summary, limitations, ethical considerations. The model details and all metric tables in `model_card.md` are generated by code. |
| **Check** | Counts and lengths; every number traced to the facts; the metrics summary quotes the main model's test PR-AUC and never presents the PageValues model as the one in use; limitations state that this is a simulation on completed sessions; ethics cover who receives coupons and chats. |
| **On failure** | Deterministic card from the same facts, marked as fallback. |

Known limit of all number-tracing gates: they check that each number exists in the facts, not that a sentence connects it to the right thing. The facts are therefore written so that each number has one clear meaning, and the outputs are reviewed by a person.

### The Contract Author agent (Data Analyst crew)

The schema, ranges, allowed values, assumptions and constraints are built by code and enforced by the validation tools. The agent only documents each column (`src/agents/contract_agent.py`).

| | |
|---|---|
| **Input** | One fact line per column (type, range or allowed values, role) plus the dataset's documented meaning of the column. |
| **Output** | A summary and, for every column, what it means and how the Data Scientist crew should use it. Added to `dataset_contract.json` as `column_docs` and rendered to `dataset_contract.md`. |
| **Check** | Exactly one doc per contract column; category-code columns described as categories; PageValues described as excluded; the target described as the target; numbers traced to the facts. The gate also confirms that the machine-checked part of the contract did not change. |
| **On failure** | Docs built from the dataset's source notes, marked as fallback. |

### The Data Validator agent (Data Analyst crew)

The Python tools decide whether the data is usable (`src/tools/data_tools.py`); the agent explains that decision and cannot change it (`src/agents/validator_agent.py`).

| | |
|---|---|
| **Input** | The pipeline status (ready / failed) and facts from `data_quality.json`: raw checks, cleaning actions, contract checks, extra checks, errors. |
| **Output** | Verdict, summary, 3–7 findings (what and why it matters), one explanation per cleaning action. `data_quality.md` always shows the tool's own record next to the agent's explanation. |
| **Check** | The verdict must equal the tools' status, one explanation per cleaning action, every number traced to the facts, lengths and counts. |
| **On failure** | Deterministic report from the same facts, marked as fallback. If the data itself is broken, the agent still explains why and the flow stops at the gate. |
| **Reproducibility** | Same reuse as the insights agent: re-checked and reused while `data_quality.json` is unchanged. |

### The intervention agent

The agent does **not** replace the model or the thresholds. The model gives a probability, the fixed rule decides
whether to intervene, and only then does the agent write the wording (`src/agents/intervention_agent.py`).

| | |
|---|---|
| **Input** | `InterventionInput`: one hesitant visit whose rule decision is coupon (returning) or chat (new). The agent re-runs the rule and refuses any other visit. |
| **Output** | `InterventionMessage`: headline, message, button text. Discount, coupon code and validity come from `config.yaml`, never from the LLM. |
| **Check** | Lengths, coupon text has the exact code and discount and no other percentage, chat text offers no discount, no mention of the model or score. It runs as a CrewAI task guardrail (one retry with feedback) and again after the run. |
| **On failure** | No API key, API error, timeout, or output that still fails the check → the fixed template from `config.yaml` is shown, marked as fallback, with the reason. The decision never changes. |

Every call is logged to `logs/intervention_agent.jsonl`. In the app, hesitant visits get a **Write the message** button.

The individual stages can still be run on their own:

```bash
python -m src.run_data_pipeline     # Data Analyst stage only
python -m src.run_model_pipeline    # Data Scientist stage only
```
