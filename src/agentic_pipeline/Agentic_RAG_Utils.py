import boto3
import bm25s
import json
import os
import Stemmer


def get_base_feature(feature: str) -> str:
    prefixes = ["time_window_filter_", "extreme_event_subset_", "aggregation_", "normalization_"]
    for prefix in prefixes:
        if feature.startswith(prefix):
            return get_base_feature(feature[len(prefix):])  # recurse
    return feature


# BUILD AND PERSIST BM25 INDEX
INDEX_PATH = "/Users/vishnugorur/PycharmProjects/pythonProject/210_cap/src/agentic_pipeline/bm25_index.pkl"
CORPUS_PATH = "/Users/vishnugorur/PycharmProjects/pythonProject/210_cap/src/agentic_pipeline/bm25_corpus.json"
ITEM_DUMP_PATH = "/Users/vishnugorur/PycharmProjects/pythonProject/210_cap/src/agentic_pipeline/full_item_dump.json"


def main():
    build_and_persist_BM25_index()
    #delete_bucket()
    #build_vector_cache_index()
def build_and_persist_BM25_index():
    dynamo = boto3.resource('dynamodb', region_name='us-east-1')
    text_db = dynamo.Table('Text_Chunks')
    response = text_db.scan()
    corpus = []

    while "LastEvaluatedKey" in response:
        response = text_db.scan(ExclusiveStartKey=response["LastEvaluatedKey"])
        corpus.extend(response["Items"])

    print(f"Total items scanned: {len(corpus)}")

    filtered_items = [item for item in corpus if len(item["text"].split()) > 15]
    filtered_texts = [item["text"] for item in filtered_items]
    print(f"Filtered items: {len(filtered_items)}")

    # full_items = [dict(item) for item in response["Items"]]
    # filtered_items = [
    #     item for item in full_items
    #     if len(item["text"].split()) > 15
    # ]
    # filtered_texts = [item["text"] for item in filtered_items]
    dir = os.path.dirname(os.path.abspath(__file__))
    index_path = os.path.join(dir, "bm25_index")

    with open(ITEM_DUMP_PATH, "w") as f:
        json.dump(filtered_items, f)

    stemmer = Stemmer.Stemmer("english")
    corpus_tokens = bm25s.tokenize(filtered_texts, stemmer=stemmer)

    retriever = bm25s.BM25()
    retriever.index(corpus_tokens)
    retriever.save(index_path)

def delete_bucket():
    s3vectors = boto3.client('s3vectors', region_name='us-east-1')
    s3vectors.delete_index(
        vectorBucketName="dense-interpretations-cache",
        indexName="climate-feat-cache-index"
    )
    s3vectors.delete_vector_bucket(
        vectorBucketName="dense-interpretations-cache"
    )
def build_vector_cache_index():
    s3vectors = boto3.client('s3vectors', region_name='us-east-1')
    s3vectors.create_index(
        vectorBucketName="dense-interpretations-cache",
        indexName="climate-feat-cache-index",
        dataType="float32",
        dimension=768,
        distanceMetric="cosine"
    )
if __name__ == "__main__":
    main()