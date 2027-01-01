import time
import json
from datetime import datetime
from pathlib import Path
from ollama import Client
from classifier import classify_prompt
from bandit import BanditEngine


# The three local models AutoPili routes between
MODELS = [
    "batiai/gemma4-e2b:q4",
    "llama3.2:3b",
    "qwen2.5-coder:1.5b",
]

# The prompt categories the classifier can return
CATEGORIES = ["code", "creative", "math", "factual"]


class AutoPiliRouter:
    def __init__(self):
        # Connect to the local Ollama server
        self.client = Client()
        # Initialize the bandit with our models and categories
        self.bandit = BanditEngine(MODELS, CATEGORIES)
        # Store every routing decision for analysis
        self.log = []
    def score_response(self, response_text, latency_seconds):
        # Faster responses score higher (30s = 0, instant = 1)
        reward_latency = max(0.0, 1.0 - (latency_seconds / 30.0))
        # Longer responses score higher up to 200 chars
        response_length = len(response_text)
        reward_length = min(1.0, response_length / 200.0)
        # Weighted combination: latency matters more
        reward = 0.6 * reward_latency + 0.4 * reward_length
        return round(reward, 4)
    def route(self, prompt):
        # Step 1: Classify the prompt into a category
        category, confidence = classify_prompt(prompt)
        # Step 2: Ask the bandit which model to use
        selected_model, samples = self.bandit.select_model(category)

        # Step 3: Call the selected model via Ollama
        start_time = time.time()
        response = self.client.chat(
            model=selected_model,
            messages=[{"role": "user", "content": prompt}],
        )
        latency = time.time() - start_time

        # Step 4: Score the response and update the bandit
        response_text = response.message.content
        reward = self.score_response(response_text, latency)
        self.bandit.update(selected_model, category, reward)

        # Step 5: Log this routing decision
        entry = {
            "timestamp": datetime.now().isoformat(),
            "prompt": prompt[:80],
            "category": category,
            "confidence": round(confidence, 3),
            "selected_model": selected_model,
            "latency_seconds": round(latency, 2),
            "reward": reward,
            "response_length": len(response_text),
        }
        self.log.append(entry)

        return {
            "response": response_text,
            "model": selected_model,
            "category": category,
            "latency": latency,
            "reward": reward,
        }
    def save_log(self, filepath="autopili_log.json"):
        # Write all routing decisions to a JSON file
        Path(filepath).write_text(json.dumps(self.log, indent=2))

    def print_summary(self):
        print("\n" + "=" * 60)
        print("AUTOPILI LEARNING SUMMARY")
        print("=" * 60)

        # Show which model the bandit prefers for each category
        preferences = self.bandit.get_preferences()
        print("\nLearned Model Preferences:")
        for category, info in preferences.items():
            print(f"  {category:10s} -> {info['best_model']} (confidence: {info['confidence']})")

        # Show aggregate routing statistics
        print(f"\nTotal queries routed: {len(self.log)}")
        if self.log:
            avg_reward = sum(e["reward"] for e in self.log) / len(self.log)
            avg_latency = sum(e["latency_seconds"] for e in self.log) / len(self.log)
            print(f"Average reward: {avg_reward:.3f}")
            print(f"Average latency: {avg_latency:.2f}s")