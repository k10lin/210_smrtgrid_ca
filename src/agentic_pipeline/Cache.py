import hashlib
import json
from dataclasses import dataclass
import pandas as pd
import boto3


@dataclass
class CacheLayer:
    table: None
    index: None
    threshold: float
    key_type: str


class PipelineCache:
    def __init__(self):
        self.s3vectors = boto3.client('s3vectors', region_name='us-east-1')
        self.dynamo = boto3.resource('dynamodb', region_name='us-east-1')

        self.cached_layers = {
            "Decomposed_query": CacheLayer(
                table=self.dynamo.Table('Decomposed_query_cache'),
                index=None,
                threshold=None,
                key_type="hash"
            ),
            "Query_intent": CacheLayer(
                table=self.dynamo.Table('Query_Intent_Cache'),
                index=None,
                threshold=None,
                key_type="hash"
            ),
            "Dense_interpretations": CacheLayer(
                table='dense-interpretations-cache',
                index="climate-feat-cache-index",
                threshold=0.90,
                key_type="semantic"
            ),
            "ToT_Plan": CacheLayer(
                table=self.dynamo.Table('ToT_Plan_cache'),
                index=None,
                threshold=None,
                key_type="hash"
            ),
            "Predictive_intent": CacheLayer(
                table=self.dynamo.Table('Predictive_Intent_Cache'),
                index=None,
                threshold=None,
                key_type="hash"
            ),
            "Predictive_processed_retrieval":CacheLayer(
                table=self.dynamo.Table('Predictive_Processed_df_Cache'),
                index=None,
                threshold=None,
                key_type="hash"
            )
        }

    def get_query(self, cache_key):
        table = self.cached_layers["Decomposed_query"].table
        response = table.get_item(Key={"cache_key": cache_key})

        item = response.get("Item")
        if not item:
            return None

        return json.loads(item["sub_queries"])

    def set_query(self, cache_key, decomposed_queries):
        table = self.cached_layers["Decomposed_query"].table

        table.put_item(Item={
            "cache_key": cache_key,
            "sub_queries": json.dumps(decomposed_queries),
        })

    def get_canonical_query(self, cache_key):
        table = self.cached_layers["Query_intent"].table
        response = table.get_item(Key={"key": cache_key})
        item = response.get("Item")
        if not item:
            return None

        return json.loads(item["canonical_sub_query"])

    def set_canonical_query(self, cache_key, canonicalized_query):
        table = self.cached_layers["Query_intent"].table

        table.put_item(Item={
	    "key": cache_key,
	    "canonical_sub_query": json.dumps(canonicalized_query.model_dump())
        })

    def get_dense_int(self, embedded_query):
        bucket = self.cached_layers["Dense_interpretations"].table
        index = self.cached_layers["Dense_interpretations"].index

        dense_rewrite = self.s3vectors.query_vectors(
            vectorBucketName=bucket,
            indexName=index,
            queryVector={"float32": embedded_query},
            topK=1,
            returnDistance=True,
            returnMetadata=True
        )
        if not dense_rewrite.get("vectors"):
            return None
        cached_payload = dense_rewrite["vectors"][0]
        # Hit in the cache_index bucket
        if cached_payload["distance"] > (1 - self.cached_layers["Dense_interpretations"].threshold):
            return cached_payload
        return None

    def set_dense_int(self, payload):
        bucket = self.cached_layers["Dense_interpretations"].table
        index = self.cached_layers["Dense_interpretations"].index

        self.s3vectors.put_vectors(
            vectorBucketName=bucket,
            indexName=index,
            vectors=[payload]
        )

    def get_tot_plan(self, cache_key):
        table = self.cached_layers["ToT_Plan"].table
        response = table.get_item(Key={"cache_key": cache_key})

        item = response.get("Item")
        if not item:
            return None

        return json.loads(item["operator_plan"])

    def set_tot_plan(self, cache_key, plan_determinants, plan):
        table = self.cached_layers["ToT_Plan"].table

        table.put_item(Item={
            "cache_key": cache_key,
            "plan_determinants": json.dumps(plan_determinants),
            "operator_plan": json.dumps(plan),
        }
        )
    def get_predictive_intent(self, cache_key):
        table = self.cached_layers["Predictive_intent"].table
        response = table.get_item(Key={"key": cache_key})
        item = response.get("Item")
        if not item:
            return None

        return json.loads(item["predictive_intent"])

    def set_predictive_intent(self, cache_key, canonicalized_query):
        table = self.cached_layers["Predictive_intent"].table

        table.put_item(Item={
	    "key": cache_key,
	    "predictive_intent": json.dumps(canonicalized_query.model_dump())
        })

    def get_predictive_processed_df(self, cache_key):
        table = self.cached_layers["Predictive_processed_retrieval"].table
        response = table.get_item(Key={"key": cache_key})
        item = response.get("Item")
        if not item:
            return None

        return pd.read_json(item["processed_df"], orient="records")

    def set_predictive_processed_df(self, cache_key, processed_df):
        table = self.cached_layers["Predictive_processed_retrieval"].table

        table.put_item(Item={
            "key": cache_key,
            "processed_df": processed_df.to_json(orient="records")
        })