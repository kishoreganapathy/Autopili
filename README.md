# AutoPili

A self-learning local LLM router in Python built on **Ollama** and **Thompson Sampling**. Instead of relying on static `if/else` routing rules, AutoPili classifies incoming prompts, samples from Beta distributions to balance exploration and exploitation, scores responses using latency and length, and updates its model preferences over time.

## Features

- **Keyword Prompt Classifier (`classifier.py`)**: Categorizes prompts into `code`, `creative`, `math`, and `factual` with a confidence score (defaulting to `factual` with `0.0` confidence on zero matches).
- **Thompson Sampling Bandit Engine (`bandit.py`)**: Tracks `Beta(alpha, beta_param)` priors per `(model, category)` pair, supports hot-adding models at runtime (`add_model()`), computes mean preferences (`get_preferences()`), and exports state (`save_state()`).
- **Orchestration & Logging (`router.py`)**: Connects Ollama's local client, scores responses (`0.6 * latency_reward + 0.4 * length_reward`), updates beliefs, prints summaries, and writes `autopili_log.json`.
- **Dashboard Entrypoint (`main.py`)**: Runs the evaluation suite and prints the learning summary.

## Project Structure

```text
autopili/
├── classifier.py   # Keyword scoring & confidence calculation
├── bandit.py       # Thompson Sampling engine & state persistence
├── router.py       # Ollama client, reward scoring, routing loop & JSON logger
└── main.py         # Test runner & live learning summary
```

## Prerequisites & Setup

1. Install and start **Ollama** locally (`http://localhost:11434`).
2. Install Python dependencies:

   ```bash
   pip install ollama==0.6.2 numpy
   ```

3. Pull the local models configured in `router.py`:

   ```bash
   ollama pull batiai/gemma4-e2b:q4
   ollama pull llama3.2:3b
   ollama pull qwen2.5-coder:1.5b
   ```

## Quick Verification

Run from inside `~/Desktop/autopili`:

```bash
python3 -c "from classifier import classify_prompt; print(classify_prompt('Write a Python function to sort a list'))"
python3 -c "from router import AutoPiliRouter; print('Router ready!')"
```

## How It Works

- **Selection**: For each category, `BanditEngine.select_model()` draws a sample from `np.random.beta(alpha, beta_param)` for every candidate model and picks the highest sample.
- **Reward Signal**: `AutoPiliRouter.score_response()` computes:
  - `reward_latency = max(0.0, 1.0 - latency_seconds / 30.0)`
  - `reward_length = min(1.0, len(response_text) / 200.0)`
  - `reward = round(0.6 * reward_latency + 0.4 * reward_length, 4)`
- **Update**: Rewards `> 0.5` increment `alpha`; rewards `<= 0.5` increment `beta_param`.

## Limitations & Next Steps

- Keyword classification is brittle on ambiguous or multi-intent prompts.
- Proxy rewards (latency + length) can favor verbose or fast-but-incorrect answers; swap in task checks (unit tests, math graders, or a judge model) for production routing.
- Add a 4th model at runtime via `add_model()` to test cold-start recovery.
