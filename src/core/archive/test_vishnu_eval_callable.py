import json
import boto3

from evaluate_vishnu_outputs_bedrock import evaluate_dynamo_items_sync

REGION = "us-east-1"
TABLE_NAME = "Final_state_logging"

def main():
    dynamodb = boto3.resource("dynamodb", region_name=REGION)
    table = dynamodb.Table(TABLE_NAME)

    response = table.scan(Limit=2)
    items = response.get("Items", [])

    print(f"Pulled {len(items)} raw DynamoDB items.\n")

    if not items:
        print("No items found.")
        return

    results = evaluate_dynamo_items_sync(items)

    print("Evaluation results:\n")
    print(json.dumps(results, indent=2, default=str))

if __name__ == "__main__":
    main()