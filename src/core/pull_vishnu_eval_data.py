import boto3
import json

REGION = "us-east-1"
TABLE_NAME = "Final_state_logging"
OUTPUT_FILE = "vishnu_eval_dataset.json"


def transform_item(item):
    retrieved_contexts = []

    structured = item.get("structured_context", "")
    unstructured = item.get("unstructured_context", "")

    if structured:
        retrieved_contexts.append(structured)
    if unstructured:
        retrieved_contexts.append(unstructured)

    return {
        "record_id": item.get("key", ""),
        "question": item.get("input", ""),
        "model_answer": item.get("answer", ""),
        "retrieved_contexts": retrieved_contexts,
        "citations": item.get("citations", []),
    }


def main():
    dynamodb = boto3.resource("dynamodb", region_name=REGION)
    table = dynamodb.Table(TABLE_NAME)

    response = table.scan(Limit=10)
    items = response.get("Items", [])

    rows = [transform_item(item) for item in items]

    with open(OUTPUT_FILE, "w") as f:
        json.dump(rows, f, indent=2)

    print(f"Saved {len(rows)} rows to {OUTPUT_FILE}")

    if rows:
        print("\nSample transformed row:\n")
        print(json.dumps(rows[0], indent=2))


if __name__ == "__main__":
    main()