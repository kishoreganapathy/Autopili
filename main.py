from router import AutoPiliRouter


# 20 test prompts: 5 per category (code, creative, math, factual)
TEST_PROMPTS = [
    "Write a Python function to reverse a linked list",
    "Debug this code: for i in range(10) print(i)",
    "Implement a binary search algorithm in Python",
    "What is the difference between a list and a tuple in Python?",
    "Write a class for a stack data structure",
    "Write a short poem about the ocean at sunset",
    "Create a story about a robot learning to paint",
    "Imagine a dialogue between the sun and the moon",
    "Compose a haiku about programming",
    "Describe a fantasy world where gravity works backwards",
    "Calculate the derivative of x^3 + 2x^2 - 5x + 3",
    "What is the probability of rolling two sixes in a row?",
    "Solve: 3x + 7 = 22",
    "Explain the formula for compound interest",
    "What is the integral of sin(x) dx?",
    "What is photosynthesis and how does it work?",
    "Explain the difference between TCP and UDP",
    "How does a refrigerator work?",
    "What caused World War I?",
    "Describe how the immune system fights viruses",
]
def main():
    router = AutoPiliRouter()

    # Print header with system info
    print("=" * 60)
    print("AUTOPILI - Self-Learning LLM Router")
    print("=" * 60)
    print(f"Models: {len(router.bandit.models)}")
    print(f"Categories: {router.bandit.categories}")
    print(f"Test prompts: {len(TEST_PROMPTS)}")
    print("=" * 60)

    # Route each prompt and print a live progress row
    for i, prompt in enumerate(TEST_PROMPTS, 1):
        result = router.route(prompt)
        print(
            f"[{i:2d}/{len(TEST_PROMPTS)}] "
            f"{result['category']:8s} | "
            f"{result['model']:25s} | "
            f"{result['latency']:.1f}s | "
            f"reward: {result['reward']:.3f} | "
            f"{prompt[:40]}..."
        )

    # Print learned preferences and save data to disk
    router.print_summary()
    router.save_log()
    router.bandit.save_state()
    print("\nLog saved to autopili_log.json")
    print("Bandit state saved to bandit_state.json")


if __name__ == "__main__":
    main()