# OpenAI Python API Starter Project

Call OpenAI models directly from Python using the modern `openai >= 1.0.0` SDK and `python-dotenv`, with hands-on scripts, an interactive web playground, a Jupyter Notebook, and automated tests covering `system` messages, `max_tokens`, `temperature`, and interactive chat.

> Project inspiration & requirements: [roadmap.sh — OpenAI API with Python](https://roadmap.sh/projects/openai-api-python) (`https://roadmap.sh/projects/openai-api-python`)

## Project Structure

- `01_first_call.py` — Minimal API call using `client.chat.completions.create()` with token usage and `finish_reason` output.
- `02_experiment_parameters.py` — Side-by-side experiments for `system` messages (tutor, CS reference, JSON-only), `max_tokens` (`25` vs. `150`), and `temperature` (`0.0`, `0.7`, `1.3`).
- `03_interactive_chat.py` — Interactive CLI script taking user input with `--model`, `--system`, `--temperature`, `--max-tokens`, `--stateless`, and live slash commands (`/temp`, `/max-tokens`, `/system`, `/reset`, `/usage`, `/help`).
- `04_compare_temperatures.py` — Systematic temperature benchmark comparing multiple runs across temperatures with uniqueness & lexical diversity metrics and optional `--output-json` export.
- `web_app.py` — Interactive browser playground covering all four workflows with live OpenAI API support and a Demo Mode fallback.
- `openai_api_walkthrough.ipynb` — Step-by-step Jupyter Notebook covering the full project.
- `tests/test_project.py` — Automated unit tests verifying all scripts, CLI flags, error handling, and notebook cell syntax.
- `.env.example` — Environment variable template (`OPENAI_API_KEY` and optional `OPENAI_MODEL`).
- `requirements.txt` — Python dependencies (`openai>=1.0.0`, `python-dotenv>=1.0.0`).

## Setup

1. Create an OpenAI account and generate an API key at [platform.openai.com/api-keys](https://platform.openai.com/api-keys).
2. Activate the pre-installed virtual environment:
   ```bash
   source .venv/bin/activate
   ```
   Or install dependencies into your own environment:
   ```bash
   pip install -r requirements.txt
   ```
3. Store your API key in an environment variable or `.env` file:
   ```bash
   cp .env.example .env
   # Edit .env and set OPENAI_API_KEY=sk-...
   ```

## Running the Scripts

```bash
# 1. Make your first API call
python 01_first_call.py
python 01_first_call.py --prompt "What is an LLM in one sentence?"

# 2. Experiment with system messages, max_tokens, and temperature
python 02_experiment_parameters.py
python 02_experiment_parameters.py --experiment system

# 3. Run the interactive CLI
python 03_interactive_chat.py
python 03_interactive_chat.py --temperature 0.2 --max-tokens 150 --system "You are a concise Python mentor."

# 4. Compare outputs systematically across temperatures
python 04_compare_temperatures.py --temperatures 0.0 0.5 1.0 1.4 --runs 3
python 04_compare_temperatures.py --output-json temp_results.json
```

## Running the Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

## Modern (`>= 1.0.0`) vs. Legacy (2023) Syntax

| Concept | Legacy (`openai < 1.0`, deprecated) | Modern (`openai >= 1.0.0`) |
| --- | --- | --- |
| Import & client | `import openai`<br>`openai.api_key = os.getenv(...)` | `from openai import OpenAI`<br>`client = OpenAI()` |
| Chat completion | `openai.ChatCompletion.create(...)` | `client.chat.completions.create(...)` |
| Read text | `response["choices"][0]["message"]["content"]` | `response.choices[0].message.content` |

## Key Concepts

- **Tokens**: Models process text in chunks called tokens (~4 characters or ~3/4 of a word in English). Both `prompt_tokens` and `completion_tokens` count toward total usage.
- **`system` message**: Sets persona, tone, and output format constraints before the user prompt.
- **`max_tokens`**: Caps generated tokens; if reached before natural completion, `finish_reason` is `"length"` instead of `"stop"`.
- **`temperature`**: Controls sampling randomness (`0.0` = most deterministic, `0.7` = balanced, `> 1.0` = more varied/creative).
