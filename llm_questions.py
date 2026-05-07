import requests

MODEL = "mistral"

def ask_llm(question, system_prompt=""):
    full_prompt = f"{system_prompt}\n\n{question}" if system_prompt else question
    payload = {
        "model": MODEL,
        "prompt": full_prompt,
        "stream": False
    }
    response = requests.post("http://localhost:11434/api/generate", json=payload)
    return response.json()["response"]

# ---- CATEGORY 1: Open-ended ----
open_ended = [
    "Summarize the history of poker and how it became a popular competitive sport.",
    "Describe the key differences between AI and traditional programming, and how AI is changing everyday life.",
    "Explain the importance of a skincare routine and what ingredients a beginner should look for."
]

# ---- CATEGORY 2: Reasoning with prompt engineering ----
reasoning = [
    {
        "system": """Rules: Given a poker hand, classify it as STRONG or WEAK.
Examples:
- 'Ace, Ace, Ace, King, King' → STRONG (full house with aces)
- '2, 5, 7, 9, Jack of mixed suits' → WEAK (high card only)""",
        "question": "A player holds: King of spades, King of hearts, King of clubs, 3 of diamonds, 7 of hearts. Strong or weak?"
    },
    {
        "system": """Rules: Given a list of ingredients, classify the dish as HEALTHY or UNHEALTHY.
Examples:
- 'Grilled chicken, brown rice, steamed broccoli, olive oil' → HEALTHY
- 'White bread, processed cheese, mayonnaise, bacon' → UNHEALTHY""",
        "question": "The dish contains: salmon, quinoa, avocado, spinach, and lemon juice. Healthy or unhealthy?"
    },
    {
        "system": """Rules: Decide the best badminton shot to play given the situation. Show your reasoning.
Examples:
- 'Opponent is at the net and you are at the back' → Play a lob shot to send them to the back court
- 'Opponent is at the back and you are at the net' → Play a drop shot close to the net""",
        "question": "You are in the middle of the court, your opponent is out of position on the left side. What shot should you play and why?"
    }
]

# ---- CATEGORY 3: Single-word / True-False ----
single_word = [
    "Answer with only True or False, no explanation: In badminton, a match is typically played as best of 3 games.",
    "Answer with only True or False, no explanation: In poker, a flush beats a full house.",
    "Answer with only True or False, no explanation: Reading books regularly has been shown to improve empathy and reduce stress.",
    "Answer with only True or False, no explanation: SPF in sunscreen stands for Sun Protection Formula.",
    "Answer with only True or False, no explanation: GPT stands for Generative Pre-trained Transformer.",
    "Answer with only True or False, no explanation: Sushi originally came from China."
]

# ---- RUN EVERYTHING ----
print("\n===== CATEGORY 1: OPEN-ENDED =====")
for q in open_ended:
    print(f"\nQ: {q}")
    print(f"A: {ask_llm(q)}")
    print("-" * 60)

print("\n===== CATEGORY 2: REASONING WITH PROMPT ENGINEERING =====")
for item in reasoning:
    print(f"\nQ: {item['question']}")
    print(f"A: {ask_llm(item['question'], item['system'])}")
    print("-" * 60)

print("\n===== CATEGORY 3: SINGLE-WORD ANSWERS =====")
for q in single_word:
    print(f"\nQ: {q}")
    print(f"A: {ask_llm(q)}")
    print("-" * 60)
