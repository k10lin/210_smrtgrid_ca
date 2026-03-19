import json
from rag_query import ask, get_collection

from dotenv import load_dotenv
load_dotenv()

# load vector database
collection = get_collection()

# load gold questions
with open("gold_questions.json") as f:
    questions = json.load(f)

results = []

for q in questions:
    result = ask(
        q["question"],
        collection,
        eval_mode=True,
        show_sources=False,
        print_answer=False
    )

    results.append({
        "question": q["question"],
        "gold_answer": q["gold_answer"],
        "model_answer": result["model_answer"],
        "retrieved_contexts": result["retrieved_contexts"]
    })

# save evaluation dataset
with open("rag_eval_dataset.json", "w") as f:
    json.dump(results, f, indent=2)

print("Saved evaluation dataset.")