import json
import os
import asyncio
import pandas as pd

from dotenv import load_dotenv
from openai import AsyncOpenAI

from ragas.llms import llm_factory
from ragas.embeddings.base import embedding_factory
from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
)

load_dotenv()

INPUT_FILE = "rag_eval_dataset.json"
OUTPUT_FILE = "eval_results_ragas.csv"

# ----------------------------
# OpenAI clients for Ragas
# ----------------------------
openai_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

ragas_llm = llm_factory(
    "gpt-4o-mini",
    client=openai_client,
    provider="openai",
    temperature=0,
)

ragas_embeddings = embedding_factory(
    "openai",
    client=openai_client,
)

# ----------------------------
# Load + prep data
# ----------------------------
def load_data():
    with open(INPUT_FILE, "r") as f:
        return json.load(f)


def flatten_context_list(row):
    if "retrieved_contexts" in row and row["retrieved_contexts"]:
        return [str(x) for x in row["retrieved_contexts"]]

    if "chunks" in row and row["chunks"]:
        if isinstance(row["chunks"][0], dict):
            return [chunk.get("text", "") for chunk in row["chunks"]]
        return [str(x) for x in row["chunks"]]

    return []


# ----------------------------
# Custom adherence judge
# ----------------------------
async def judge_adherence(question, model_answer):
    prompt = f"""
You are evaluating a RAG system answer for domain adherence.

Question:
{question}

Model Answer:
{model_answer}

Determine whether the answer stays within the intended scope of the question and the project domain.

The intended domain is:
- California electricity demand
- utilities and grid planning
- climate-informed forecasting
- ClimateFEAT / CEC forecasting context

Rubric:
0 = Off-topic or clearly outside the intended domain/scope.
1 = Mostly on-topic, but includes noticeable drift, unnecessary speculation, or content outside the intended scope.
2 = Fully adherent: stays focused on the question and the intended project domain.

Return ONLY a single number: 0, 1, or 2.
""".strip()

    response = await openai_client.responses.create(
        model="gpt-4o-mini",
        input=prompt,
    )

    text = response.output_text.strip()

    if text not in {"0", "1", "2"}:
        return None

    return int(text)


# ----------------------------
# Ragas metric scoring
# ----------------------------
faithfulness_metric = Faithfulness(llm=ragas_llm)
answer_relevancy_metric = AnswerRelevancy(
    llm=ragas_llm,
    embeddings=ragas_embeddings,
)
context_precision_metric = ContextPrecision(llm=ragas_llm)


async def score_row(row):
    contexts = flatten_context_list(row)

    # Faithfulness
    faith_result = await faithfulness_metric.ascore(
        user_input=row["question"],
        response=row["model_answer"],
        retrieved_contexts=contexts,
    )
    faithfulness = getattr(faith_result, "value", faith_result)

    # Answer Relevancy
    ans_rel_result = await answer_relevancy_metric.ascore(
        user_input=row["question"],
        response=row["model_answer"],
    )
    answer_relevancy = getattr(ans_rel_result, "value", ans_rel_result)

    # Context Precision (closest built-in replacement for your old document relevancy)
    ctx_prec_result = await context_precision_metric.ascore(
        user_input=row["question"],
        retrieved_contexts=contexts,
        reference=row["gold_answer"],
    )
    context_precision = getattr(ctx_prec_result, "value", ctx_prec_result)

    # Custom adherence
    adherence = await judge_adherence(
        row["question"],
        row["model_answer"],
    )

    # Normalize adherence from 0/1/2 to 0/0.5/1
    adherence_norm = adherence / 2 if adherence is not None else None

    overall_score = None
    if adherence_norm is not None:
        overall_score = (
            0.35 * answer_relevancy
            + 0.25 * faithfulness
            + 0.20 * adherence_norm
            + 0.20 * context_precision
        )

    return {
        "question": row["question"],
        "gold_answer": row["gold_answer"],
        "model_answer": row["model_answer"],
        "answer_relevancy": answer_relevancy,
        "faithfulness": faithfulness,
        "adherence": adherence,
        "document_relevancy": context_precision,
        "overall_score": overall_score,
    }


async def main_async():
    records = load_data()[:1] #first 1 for testing

    rows = []
    for i, row in enumerate(records, start=1):
        print(f"Scoring Q{i}/{len(records)}...")
        result = await score_row(row)
        rows.append(result)

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_FILE, index=False)

    print("\nMetric Summary")
    print("--------------")
    print(f"Answer Relevancy Avg: {df['answer_relevancy'].mean():.3f}")
    print(f"Faithfulness Avg: {df['faithfulness'].mean():.3f}")
    print(f"Document Relevancy Avg: {df['document_relevancy'].mean():.3f}")

    valid_adherence = df["adherence"].dropna()
    if not valid_adherence.empty:
        print(f"Adherence Avg: {valid_adherence.mean():.3f} / 2")
    else:
        print("Adherence Avg: no valid scores")

    valid_overall = df["overall_score"].dropna()
    if not valid_overall.empty:
        print(f"Overall Score Avg: {valid_overall.mean():.3f}")
    else:
        print("Overall Score Avg: no valid scores")

    print(f"\nSaved per-question results to {OUTPUT_FILE}")


if __name__ == "__main__":
    asyncio.run(main_async())