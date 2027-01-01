import numpy as np
import json
from pathlib import Path


class BanditEngine:
    def __init__(self, models, categories):
        # Store the list of models and categories this engine tracks
        self.models = list(models)
        self.categories = list(categories)
        # Alpha and beta_param form the Beta distribution for each (model, category) pair
        self.alpha = {}
        self.beta_param = {}

        # Initialize with uniform priors: Beta(1, 1) = no prior preference
        for model in self.models:
            for category in self.categories:
                key = (model, category)
                self.alpha[key] = 1.0
                self.beta_param[key] = 1.0
    def select_model(self, category):
        # Sample from each model's Beta distribution for this category
        samples = {}
        for model in self.models:
            key = (model, category)
            sample = np.random.beta(self.alpha[key], self.beta_param[key])
            samples[model] = sample
        # Pick the model with the highest sampled value
        best_model = max(samples, key=samples.get)
        return best_model, samples
    def update(self, model, category, reward):
        # Update the Beta distribution based on reward quality
        key = (model, category)
        if reward > 0.5:
            # Good response: increment alpha (successes)
            self.alpha[key] += 1.0
        else:
            # Poor response: increment beta_param (failures)
            self.beta_param[key] += 1.0
    def add_model(self, model_name):
        # Register a new model with fresh uninformative priors
        if model_name in self.models:
            return
        self.models.append(model_name)
        for category in self.categories:
            key = (model_name, category)
            self.alpha[key] = 1.0
            self.beta_param[key] = 1.0

    def get_preferences(self):
        # Calculate which model has the highest mean reward per category
        preferences = {}
        for category in self.categories:
            best_model = None
            best_mean = -1
            for model in self.models:
                key = (model, category)
                mean = self.alpha[key] / (self.alpha[key] + self.beta_param[key])
                if mean > best_mean:
                    best_mean = mean
                    best_model = model
            preferences[category] = {
                "best_model": best_model,
                "confidence": round(best_mean, 3),
            }
        return preferences

    def save_state(self, filepath="bandit_state.json"):
        # Serialize the full bandit state to a JSON file
        state = {
            "models": self.models,
            "categories": self.categories,
            "alpha": {f"{k[0]}|{k[1]}": v for k, v in self.alpha.items()},
            "beta": {f"{k[0]}|{k[1]}": v for k, v in self.beta_param.items()},
        }
        Path(filepath).write_text(json.dumps(state, indent=2))