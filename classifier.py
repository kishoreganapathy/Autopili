CATEGORY_KEYWORDS = {
    "code": [
        "function", "code", "program", "debug", "error", "syntax",
        "python", "javascript", "html", "css", "api", "class",
        "variable", "loop", "array", "algorithm", "implement",
        "refactor", "compile", "import", "def", "return"
    ],
    "creative": [
        "story", "poem", "write", "creative", "imagine", "fiction",
        "character", "narrative", "describe", "metaphor", "song",
        "dialogue", "scene", "fantasy", "adventure", "compose"
    ],
    "math": [
        "calculate", "math", "equation", "solve", "integral",
        "derivative", "probability", "statistics", "formula",
        "algebra", "geometry", "number", "sum", "multiply", "proof"
    ],
    "factual": [
        "what is", "explain", "how does", "define", "history",
        "science", "why", "difference between", "compare",
        "list", "facts", "tell me about", "describe how"
    ],
}

def classify_prompt(prompt):
    prompt_lower = prompt.lower()
    scores = {}

    for category, keywords in CATEGORY_KEYWORDS.items():
        score = 0
        for keyword in keywords:
            if keyword in prompt_lower:
                score += 1
        scores[category] = score

    total = sum(scores.values())
    if total == 0:
        return "factual", 0.0

    best_category = max(scores, key=scores.get)
    confidence = scores[best_category] / total

    return best_category, confidence