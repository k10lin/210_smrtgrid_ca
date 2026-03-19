import asyncio
import json
from typing import Any, Dict, List

import boto3
import pandas as pd
from ragas import evaluate
from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, AnswerRelevancy, RubricsScore

try:
    # Available in newer Ragas versions.
    from ragas.metrics import ContextRelevance
except ImportError:
    ContextRelevance = None

from langchain_aws import ChatBedrock


REGION = "us-east-1"
TABLE_NAME = "Final_state_logging"
OUTPUT_FILE = "vishnu_eval_results_ragas.csv"
LIMIT = 10

# Bedrock model used by the evaluator/judge.
# This does NOT change Vishnu's model output; it only changes the scoring model.
EVAL_MODEL_ID = "us.anthropic.claude-sonnet-4-6"
TEMPERATURE = 0.0
MAX_TOKENS = 512


def build_evaluator_llm() -> LangchainLLMWrapper:
    bedrock_llm = ChatBedrock(
        model_id=EVAL_MODEL_ID,
        region_name=REGION,
        model_kwargs={
            "temperature": TEMPERATURE,
            "max_tokens": MAX_TOKENS,
        },
    )
    return LangchainLLMWrapper(bedrock_llm)


def load_json_records(input_file: str) -> List[Dict[str, Any]]:
    with open(input_file, "r") as f:
        return json.load(f)


def transform_dynamo_item(item: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a raw DynamoDB Final_state_logging item into a flat evaluator record."""
    retrieved_contexts: List[str] = []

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


def to_single_turn_sample(row: Dict[str, Any]) -> SingleTurnSample:
    return SingleTurnSample(
        user_input=row.get("question", ""),
        response=row.get("model_answer", ""),
        retrieved_contexts=row.get("retrieved_contexts", []),
    )


def build_metrics(evaluator_llm: LangchainLLMWrapper):
    """
    Build the Ragas metrics.

    Notes:
    - Faithfulness is the native Ragas equivalent of your manual faithfulness judge.
    - AnswerRelevancy is useful if you want a native response-on-question quality signal.
    - ContextRelevance is the closest native Ragas equivalent to your manual
      document_relevancy metric. If your installed Ragas version does not expose it,
      we skip it gracefully.
    - RubricsScore is used for your custom adherence score on a 0/1/2 rubric.
    """
    adherence_rubric = {
        "score0_description": (
            "Off-topic or clearly outside the intended domain/scope of California "
            "electricity demand, utilities, grid planning, climate-informed forecasting, "
            "or the ClimateFEAT/CEC forecasting context."
        ),
        "score1_description": (
            "Mostly on-topic, but includes noticeable drift, unnecessary speculation, "
            "or only partial alignment with the intended project domain."
        ),
        "score2_description": (
            "Fully adherent: stays focused on the question and the intended project "
            "domain of California electricity demand, utilities, grid planning, "
            "climate-informed forecasting, and the ClimateFEAT/CEC forecasting context."
        ),
    }

    metrics = [
        Faithfulness(llm=evaluator_llm),
        AnswerRelevancy(llm=evaluator_llm),
        RubricsScore(name="adherence", rubrics=adherence_rubric, llm=evaluator_llm),
    ]

    if ContextRelevance is not None:
        metrics.insert(1, ContextRelevance(llm=evaluator_llm))

    return metrics


def evaluate_records_sync(records: List[Dict[str, Any]]) -> pd.DataFrame:
    evaluator_llm = build_evaluator_llm()
    metrics = build_metrics(evaluator_llm)

    samples = [to_single_turn_sample(row) for row in records]
    dataset = EvaluationDataset(samples=samples)

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        raise_exceptions=False,
        show_progress=True,
    )

    scores_df = result.to_pandas()
    base_df = pd.DataFrame(records)

    # Join original metadata back onto the Ragas output.
    df = pd.concat(
        [
            base_df[["record_id", "question", "model_answer", "citations"]].reset_index(drop=True),
            scores_df.reset_index(drop=True),
        ],
        axis=1,
    )

    # Normalize adherence from 0/1/2 to 0-1 so it can be combined with the other metrics.
    if "adherence" in df.columns:
        df["adherence_norm"] = pd.to_numeric(df["adherence"], errors="coerce") / 2.0

    # Use the closest available Ragas native retrieval metric.
    retrieval_metric_col = None
    if "nv_context_relevance" in df.columns:
        retrieval_metric_col = "nv_context_relevance"
    elif "context_relevance" in df.columns:
        retrieval_metric_col = "context_relevance"

    # Recreate your overall weighted score as closely as possible.
    if retrieval_metric_col and "faithfulness" in df.columns and "adherence_norm" in df.columns:
        df["overall_score"] = (
            0.4 * pd.to_numeric(df["faithfulness"], errors="coerce")
            + 0.3 * pd.to_numeric(df[retrieval_metric_col], errors="coerce")
            + 0.3 * pd.to_numeric(df["adherence_norm"], errors="coerce")
        )
    elif "faithfulness" in df.columns and "adherence_norm" in df.columns:
        # Fallback if ContextRelevance is unavailable in the installed Ragas version.
        df["overall_score"] = (
            0.57 * pd.to_numeric(df["faithfulness"], errors="coerce")
            + 0.43 * pd.to_numeric(df["adherence_norm"], errors="coerce")
        )

    return df


def evaluate_json_file_sync(input_file: str) -> pd.DataFrame:
    records = load_json_records(input_file)
    return evaluate_records_sync(records)


def fetch_dynamo_items(limit: int = LIMIT) -> List[Dict[str, Any]]:
    dynamodb = boto3.resource("dynamodb", region_name=REGION)
    table = dynamodb.Table(TABLE_NAME)

    print(f"Approximate item count in table: {table.item_count}")

    items: List[Dict[str, Any]] = []
    response = table.scan(Limit=limit)
    items.extend(response.get("Items", []))

    while "LastEvaluatedKey" in response and len(items) < limit:
        response = table.scan(
            ExclusiveStartKey=response["LastEvaluatedKey"],
            Limit=limit,
        )
        items.extend(response.get("Items", []))

    items = items[:limit]
    print(f"Number of items pulled: {len(items)}")
    return items


def print_metric_summary(df: pd.DataFrame) -> None:
    print("\nMetric Summary")
    print("--------------")

    for col in [
        "faithfulness",
        "answer_relevancy",
        "nv_context_relevance",
        "context_relevance",
        "adherence",
        "adherence_norm",
        "overall_score",
    ]:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").dropna()
            if not vals.empty:
                print(f"{col}: {vals.mean():.3f}")
            else:
                print(f"{col}: no valid scores")


async def main_async() -> None:
    items = fetch_dynamo_items(limit=LIMIT)

    if not items:
        print(f"No items found in {TABLE_NAME}.")
        return

    records = [transform_dynamo_item(item) for item in items]
    df = await asyncio.to_thread(evaluate_records_sync, records)
    df.to_csv(OUTPUT_FILE, index=False)

    print_metric_summary(df)
    print(f"\nSaved per-record results to {OUTPUT_FILE}")


if __name__ == "__main__":
    asyncio.run(main_async())
