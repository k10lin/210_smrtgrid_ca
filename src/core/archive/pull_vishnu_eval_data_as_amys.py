import boto3
import json

REGION = "us-east-1"
TABLE_NAME = "Final_state_logging"
OUTPUT_FILE = "eval_dataset.json"

# OPTIONAL: load gold answers from a file
GOLD_FILE = "rag_eval_dataset.json"  # or amy dataset


def load_gold_answers():
    try:
        with open(GOLD_FILE, "r") as f:
            gold_data = json.load(f)

        # map question → gold_answer
        return {
            row["question"]: row["gold_answer"]
            for row in gold_data
            if "gold_answer" in row
        }
    except Exception:
        print("No gold file found — using empty gold answers")
        return {}


def flatten_context(item):
    contexts = []

    structured = item.get("structured_context", "")
    unstructured = item.get("unstructured_context", "")

    if structured:
        contexts.append(structured)

    if unstructured:
        contexts.append(unstructured)

    return contexts


def transform_item(item, gold_lookup):
    question = item.get("input", "")

    return {
        "question": question,
        "gold_answer": gold_lookup.get(question, ""),  # <-- key change
        "model_answer": item.get("answer", ""),
        "retrieved_contexts": flatten_context(item),
    }


def main():
    dynamodb = boto3.resource("dynamodb", region_name=REGION)
    table = dynamodb.Table(TABLE_NAME)

    response = table.scan(Limit=10)
    items = response.get("Items", [])

    gold_lookup = load_gold_answers()

    rows = [transform_item(item, gold_lookup) for item in items]

    with open(OUTPUT_FILE, "w") as f:
        json.dump(rows, f, indent=2)

    print(f"Saved {len(rows)} rows to {OUTPUT_FILE}")

    if rows:
        print("\nSample row:\n")
        print(json.dumps(rows[0], indent=2))


if __name__ == "__main__":
    main()