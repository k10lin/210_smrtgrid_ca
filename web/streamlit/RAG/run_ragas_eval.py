import json
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision

with open("rag_eval_dataset.json") as f:
    dataset = json.load(f)

results = evaluate(
    dataset,
    metrics=[
        faithfulness,
        answer_relevancy,
        context_precision
    ]
)

print(results)