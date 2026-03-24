import json
import os


def load_json(file_path):
    with open(file_path, "r") as f:
        return json.load(f)


def extract_gold_map(gold_data):
    gold_map = {}

    for item in gold_data:
        question = item.get("question")
        if not question:
            continue

        gold_answer = (
            item.get("gold_answer")
            or item.get("answer")
            or item.get("reference_answer")
            or ""
        )

        gold_map[question] = gold_answer

    return gold_map


def extract_model_map(output_data):
    model_map = {}
    context_map = {}

    for item in output_data:
        question = item.get("question")
        if not question:
            continue

        model_answer = (
            item.get("model_answer")
            or item.get("answer")
            or item.get("response")
            or item.get("output")
            or ""
        )

        contexts = (
            item.get("retrieved_contexts")
            or item.get("contexts")
            or item.get("documents")
            or []
        )

        model_map[question] = model_answer
        context_map[question] = contexts

    return model_map, context_map


def merge_datasets(gold_map, model_map, context_map):
    # INTERSECTION instead of UNION:
    shared_questions = set(gold_map.keys()).intersection(set(model_map.keys()))

    merged = []

    for q in sorted(shared_questions):
        merged.append({
            "question": q,
            "gold_answer": gold_map[q],
            "model_answer": model_map[q],
            "retrieved_contexts": context_map.get(q, []),
        })

    return merged


def main():
    gold_file = "gold_questions.json"
    output_file = "output_dataset.json"
    dest_file = "eval_dataset.json"

    if not os.path.exists(gold_file):
        raise FileNotFoundError(f"{gold_file} not found")
    if not os.path.exists(output_file):
        raise FileNotFoundError(f"{output_file} not found")

    gold_data = load_json(gold_file)
    output_data = load_json(output_file)

    gold_map = extract_gold_map(gold_data)
    model_map, context_map = extract_model_map(output_data)

    merged = merge_datasets(gold_map, model_map, context_map)

    with open(dest_file, "w") as f:
        json.dump(merged, f, indent=2)

    # Debug / sanity checks
    total = len(merged)
    with_gold = sum(1 for x in merged if x["gold_answer"])
    with_model = sum(1 for x in merged if x["model_answer"])
    with_context = sum(1 for x in merged if x["retrieved_contexts"])

    print("✅ Intersection merge complete!")
    print(f"Total shared questions: {total}")
    print(f"With gold answers: {with_gold}")
    print(f"With model answers: {with_model}")
    print(f"With contexts: {with_context}")


if __name__ == "__main__":
    main()