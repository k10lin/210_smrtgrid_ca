import boto3
import json

# -----------------------------
# CONFIG
# -----------------------------
REGION = "us-east-1"   # change if needed
TABLE_NAME = "Final_state_logging"  # <-- update this

# -----------------------------
# CONNECT TO DYNAMODB
# -----------------------------
dynamodb = boto3.resource("dynamodb", region_name=REGION)

# -----------------------------
# LIST TABLES (sanity check)
# -----------------------------
print("\nAvailable DynamoDB Tables:")
for table in dynamodb.tables.all():
    print(f" - {table.name}")

# -----------------------------
# LOAD TABLE
# -----------------------------
print(f"\nConnecting to table: {TABLE_NAME}")
table = dynamodb.Table(TABLE_NAME)

# -----------------------------
# SCAN SAMPLE RECORDS
# -----------------------------
print("\nFetching sample records...\n")

try:
    response = table.scan(Limit=5)
    items = response.get("Items", [])

    if not items:
        print("No items found in table.")
    else:
        for i, item in enumerate(items):
            print(f"Item {i+1}:")
            print(json.dumps(item, indent=2, default=str))
            print("\n" + "-"*50 + "\n")

except Exception as e:
    print("Error fetching data:")
    print(e)