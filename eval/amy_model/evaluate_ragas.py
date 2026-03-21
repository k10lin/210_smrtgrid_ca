import json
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

INPUT_FILE = "eval_dataset_test.json"
OUTPUT_FILE = "eval_results_ragas_test.csv"

# ----------------------------
# Token / size guards
# ----------------------------
MAX_CONTEXTS_FOR_FAITHFULNESS = 2
MAX_CONTEXTS_FOR_CONTEXT_PRECISION = 3
MAX_CHARS_PER_CONTEXT = 1000
MAX_ANSWER_CHARS = 1200
MAX_QUESTION_CHARS = 500

# ----------------------------
# OpenAI clients for Ragas
# ----------------------------
openai_client = AsyncOpenAI()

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


def truncate_text(text, max_chars):
    if text is None:
        return ""
    text = str(text).strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + " [TRUNCATED]"


def flatten_context_list(row):
    contexts = []

    if "retrieved_contexts" in row and row["retrieved_contexts"]:
        contexts = [str(x) for x in row["retrieved_contexts"]]
    elif "chunks" in row and row["chunks"]:
        if isinstance(row["chunks"][0], dict):
            contexts = [str(chunk.get("text", "")) for chunk in row["chunks"]]
        else:
            contexts = [str(x) for x in row["chunks"]]

    cleaned = []
    for c in contexts:
        c = truncate_text(c, MAX_CHARS_PER_CONTEXT)
        if c.strip():
            cleaned.append(c)

    return cleaned


# ----------------------------
# Custom adherence judge
# ----------------------------
async def judge_adherence(question, model_answer):
    prompt = f"""
You are evaluating a RAG system answer for domain adherence.

Question:
{truncate_text(question, MAX_QUESTION_CHARS)}

Model Answer:
{truncate_text(model_answer, MAX_ANSWER_CHARS)}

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

    try:
        response = await openai_client.responses.create(
            model="gpt-4o-mini",
            input=prompt,
        )
        text = response.output_text.strip()
        if text not in {"0", "1", "2"}:
            return None
        return int(text)
    except Exception as e:
        print(f"  adherence failed: {e}")
        return None


# ----------------------------
# Custom completeness judge
# ----------------------------
async def judge_completeness(question, model_answer, gold_answer=""):
    prompt = f"""
You are evaluating a RAG system answer for completeness.

Question:
{truncate_text(question, MAX_QUESTION_CHARS)}

Gold Answer (for reference on what a complete answer should cover):
{truncate_text(gold_answer, MAX_ANSWER_CHARS)}

Model Answer:
{truncate_text(model_answer, MAX_ANSWER_CHARS)}

Your job is to score ONLY completeness.

Focus on whether the model answer covers all major parts of the question.
Do NOT score factual correctness unless an error clearly makes the answer incomplete.
Do NOT score style, tone, or writing quality.
Do NOT require exact wording from the gold answer.
Use the gold answer only to understand what a complete answer should include.

Rubric:
0 = Incomplete. Misses one or more major parts of the question.
1 = Partially complete. Addresses the main idea, but leaves out an important component, comparison, explanation, or sub-question.
2 = Complete. Covers all major parts of the question.

Return ONLY a single number: 0, 1, or 2.
""".strip()

    try:
        response = await openai_client.responses.create(
            model="gpt-4o-mini",
            input=prompt,
        )
        text = response.output_text.strip()
        if text not in {"0", "1", "2"}:
            return None
        return int(text)
    except Exception as e:
        print(f"  completeness failed: {e}")
        return None


# ----------------------------
# Ragas metric scoring
# ----------------------------
faithfulness_metric = Faithfulness(llm=ragas_llm)
answer_relevancy_metric = AnswerRelevancy(
    llm=ragas_llm,
    embeddings=ragas_embeddings,
)
context_precision_metric = ContextPrecision(llm=ragas_llm)


async def safe_faithfulness(question, model_answer, contexts):
    if not model_answer.strip() or not contexts:
        return None

    short_question = truncate_text(question, MAX_QUESTION_CHARS)
    short_answer = truncate_text(model_answer, MAX_ANSWER_CHARS)
    short_contexts = contexts[:MAX_CONTEXTS_FOR_FAITHFULNESS]

    try:
        result = await faithfulness_metric.ascore(
            user_input=short_question,
            response=short_answer,
            retrieved_contexts=short_contexts,
        )
        return getattr(result, "value", result)
    except Exception as e:
        print(f"  faithfulness failed: {e}")
        return None


async def safe_answer_relevancy(question, model_answer):
    if not model_answer.strip():
        return None

    short_question = truncate_text(question, MAX_QUESTION_CHARS)
    short_answer = truncate_text(model_answer, MAX_ANSWER_CHARS)

    try:
        result = await answer_relevancy_metric.ascore(
            user_input=short_question,
            response=short_answer,
        )
        return getattr(result, "value", result)
    except Exception as e:
        print(f"  answer relevancy failed: {e}")
        return None


async def safe_context_precision(question, gold_answer, contexts):
    if not gold_answer.strip() or not contexts:
        return None

    short_question = truncate_text(question, MAX_QUESTION_CHARS)
    short_gold = truncate_text(gold_answer, MAX_ANSWER_CHARS)
    short_contexts = contexts[:MAX_CONTEXTS_FOR_CONTEXT_PRECISION]

    try:
        result = await context_precision_metric.ascore(
            user_input=short_question,
            retrieved_contexts=short_contexts,
            reference=short_gold,
        )
        return getattr(result, "value", result)
    except Exception as e:
        print(f"  context precision failed: {e}")
        return None


def safe_overall(
    answer_relevancy,
    faithfulness,
    adherence_norm,
    context_precision,
    completeness_norm,
):
    weighted_sum = 0.0
    weight_total = 0.0

    if answer_relevancy is not None:
        weighted_sum += 0.25 * answer_relevancy
        weight_total += 0.25
    if faithfulness is not None:
        weighted_sum += 0.25 * faithfulness
        weight_total += 0.25
    if adherence_norm is not None:
        weighted_sum += 0.15 * adherence_norm
        weight_total += 0.15
    if context_precision is not None:
        weighted_sum += 0.15 * context_precision
        weight_total += 0.15
    if completeness_norm is not None:
        weighted_sum += 0.20 * completeness_norm
        weight_total += 0.20

    if weight_total == 0:
        return None

    return weighted_sum / weight_total


async def score_row(row):
    question = str(row.get("question", ""))
    gold_answer = str(row.get("gold_answer", ""))
    model_answer = str(row.get("model_answer", ""))
    contexts = flatten_context_list(row)

    faithfulness = await safe_faithfulness(question, model_answer, contexts)
    answer_relevancy = await safe_answer_relevancy(question, model_answer)
    context_precision = await safe_context_precision(question, gold_answer, contexts)
    adherence = await judge_adherence(question, model_answer)
    completeness = await judge_completeness(question, model_answer, gold_answer)

    adherence_norm = adherence / 2 if adherence is not None else None
    completeness_norm = completeness / 2 if completeness is not None else None

    overall_score = safe_overall(
        answer_relevancy,
        faithfulness,
        adherence_norm,
        context_precision,
        completeness_norm,
    )

    return {
        "question": question,
        "gold_answer": gold_answer,
        "model_answer": model_answer,
        "answer_relevancy": answer_relevancy,
        "faithfulness": faithfulness,
        "adherence": adherence,
        "completeness": completeness,
        "document_relevancy": context_precision,
        "overall_score": overall_score,
        "num_contexts_seen": len(contexts),
    }


async def main_async():
    records = load_data()

    rows = []
    for i, row in enumerate(records, start=1):
        print(f"Scoring Q{i}/{len(records)}...")
        result = await score_row(row)
        rows.append(result)

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_FILE, index=False)

    print("\nMetric Summary")
    print("--------------")

    for col, label in [
        ("answer_relevancy", "Answer Relevancy Avg"),
        ("faithfulness", "Faithfulness Avg"),
        ("document_relevancy", "Document Relevancy Avg"),
        ("overall_score", "Overall Score Avg"),
    ]:
        valid = df[col].dropna()
        if not valid.empty:
            print(f"{label}: {valid.mean():.3f}")
        else:
            print(f"{label}: no valid scores")

    valid_adherence = df["adherence"].dropna()
    if not valid_adherence.empty:
        print(f"Adherence Avg: {valid_adherence.mean():.3f} / 2")
    else:
        print("Adherence Avg: no valid scores")

    valid_completeness = df["completeness"].dropna()
    if not valid_completeness.empty:
        print(f"Completeness Avg: {valid_completeness.mean():.3f} / 2")
    else:
        print("Completeness Avg: no valid scores")

    print(f"\nSaved per-question results to {OUTPUT_FILE}")


if __name__ == "__main__":
    asyncio.run(main_async())