import boto3

dynamodb = boto3.resource("dynamodb", region_name="us-east-1")

for table in dynamodb.tables.all():
    print(table.name)