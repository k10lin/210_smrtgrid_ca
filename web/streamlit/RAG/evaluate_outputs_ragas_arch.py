import json
import os
import pandas as pd
import anthropic

from datasets import Dataset

from ragas import evaluate
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness

from dotenv import load_dotenv
load_dotenv()

import asyncio

INPUT_FILE = "rag_eval_dataset.json"

judge_client = anthropic.AsyncAnthropic(
    api_key=os.environ["ANTHROPIC_API_KEY"]
)

ragas_llm = llm_factory(
    "claude-sonnet-4-6",
    provider="anthropic",
    client=judge_client
)

def load_data():
    with open(INPUT_FILE, "r") as f:
        return json.load(f)
        
def flatten_context(row):
    if "retrieved_contexts" in row and row["retrieved_contexts"]:
        return row["retrieved_contexts"]

    if "chunks" in row and row["chunks"]:
        if isinstance(row["chunks"][0], dict):
            return [chunk.get("text", "") for chunk in row["chunks"]]
        return [str(x) for x in row["chunks"]]

    return []

def build_ragas_dataset(records):

    ragas_rows = []

    for row in records:
        ragas_rows.append({
            "user_input": row.get("question"),
            "response": row.get("model_answer"),
            "retrieved_contexts": flatten_context(row),
            "reference": row.get("gold_answer"),
        })

    return Dataset.from_list(ragas_rows)
    
def main():
    records = load_data()[:1]   # one row for testing
    row = records[0]

    contexts = flatten_context(row)

    print("Question:", row.get("question"))
    print("Response:", row.get("model_answer"))
    print("Reference:", row.get("gold_answer"))
    print("Num contexts:", len(contexts))

    faithfulness_metric = Faithfulness(llm=ragas_llm)

    result = asyncio.run(
        faithfulness_metric.ascore(
            user_input=row.get("question"),
            response=row.get("model_answer"),
            retrieved_contexts=contexts,
        )
    )

    print("\nFaithfulness result:")
    print(result)
    print("\nFaithfulness score:")
    print(result.value)

if __name__ == "__main__":
    main()