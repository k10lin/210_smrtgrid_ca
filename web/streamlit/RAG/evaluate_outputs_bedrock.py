import json
import asyncio
import pandas as pd
import boto3

INPUT_FILE = "rag_eval_dataset.json"
OUTPUT_FILE = "eval_results_bedrock.csv"


class BedrockJudge:
    def __init__(
        self,
        model_id: str = "us.anthropic.claude-sonnet-4-6",
        region_name: str = "us-east-1",
        temperature: float = 0.0,
        max_tokens: int = 512,
    ):
        self.model_id = model_id
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = boto3.client("bedrock-runtime", region_name=region_name)

    def ask(self, prompt: str) -> str:
        response = self.client.converse(
            modelId=self.model_id,
            messages=[
                {
                    "role": "user",
                    "content": [{"text": prompt}]
                }
            ],
            inferenceConfig={
                "maxTokens": self.max_tokens,
                "temperature": self.temperature
            }
        )
        return response["output"]["message"]["content"][0]["text"].strip()


judge = BedrockJudge()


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


def extract_json_score(text: str, key: str):
    """
    Expects model to return JSON like:
    {"score": 0.82, "reason": "..."}
    """
    try:
        data = json.loads(text)
        return float(data[key]), data.get("reason", "")
    except Exception:
        return None, f"Could not parse response: {text}"


async def judge_faithfulness(question, contexts, model_answer):
    context_text = "\n\n".join(contexts) if contexts else "(no retrieved context provided)"

    prompt = f"""
You are evaluating a RAG answer for faithfulness.

Question:
{question}

Retrieved Context:
{context_text}

Model Answer:
{model_answer}

Score from 0.0 to 1.0:
- 1.0 = every important claim in the answer is supported by the retrieved context
- 0.5 = partially supported, but includes unsupported or vague claims
- 0.0 = largely unsupported by the retrieved context

Return ONLY valid JSON:
{{"score": 0.0, "reason": "brief explanation"}}
""".strip()

    text = judge.ask(prompt)
    return extract_json_score(text, "score")


async def judge_answer_relevancy(question, model_answer, gold_answer):
    prompt = f"""
You are evaluating answer relevancy.

Question:
{question}

Gold Answer:
{gold_answer}

Model Answer:
{model_answer}

Score from 0.0 to 1.0:
- 1.0 = directly answers the question and closely matches the gold answer in meaning
- 0.5 = partially answers the question or misses important points
- 0.0 = does not answer the question or is mostly irrelevant

Return ONLY valid JSON:
{{"score": 0.0, "reason": "brief explanation"}}
""".strip()

    text = judge.ask(prompt)
    return extract_json_score(text, "score")


async def judge_document_relevancy(question, contexts, gold_answer):
    context_text = "\n\n".join(contexts) if contexts else "(no retrieved context provided)"

    prompt = f"""
You are evaluating retrieved document relevance for a RAG system.

Question:
{question}

Gold Answer:
{gold_answer}

Retrieved Context:
{context_text}

Score from 0.0 to 1.0:
- 1.0 = retrieved context is highly relevant and contains the information needed to answer well
- 0.5 = somewhat relevant but incomplete, noisy, or missing key information
- 0.0 = mostly irrelevant to the question

Return ONLY valid JSON:
{{"score": 0.0, "reason": "brief explanation"}}
""".strip()

    text = judge.ask(prompt)
    return extract_json_score(text, "score")


async def judge_adherence(question, model_answer):
    prompt = f"""
You are evaluating a RAG system answer for domain adherence.

Question:
{question}

Model Answer:
{model_answer}

The intended domain is:
- California electricity demand
- utilities and grid planning
- climate-informed forecasting
- ClimateFEAT / CEC forecasting context

Rubric:
0 = Off-topic or clearly outside the intended domain/scope.
1 = Mostly on-topic, but includes noticeable drift, unnecessary speculation, or content outside the intended scope.
2 = Fully adherent: stays focused on the question and the intended project domain.

Return ONLY valid JSON:
{{"score": 0, "reason": "brief explanation"}}
""".strip()

    text = judge.ask(prompt)

    try:
        data = json.loads(text)
        score = int(data["score"])
        if score not in {0, 1, 2}:
            return None, f"Invalid adherence score: {text}"
        return score, data.get("reason", "")
    except Exception:
        return None, f"Could not parse adherence response: {text}"


async def score_row(row):
    contexts = flatten_context_list(row)

    faithfulness, faith_reason = await judge_faithfulness(
        row["question"],
        contexts,
        row["model_answer"],
    )

    answer_relevancy, ans_reason = await judge_answer_relevancy(
        row["question"],
        row["model_answer"],
        row["gold_answer"],
    )

    document_relevancy, doc_reason = await judge_document_relevancy(
        row["question"],
        contexts,
        row["gold_answer"],
    )

    adherence, adh_reason = await judge_adherence(
        row["question"],
        row["model_answer"],
    )

    adherence_norm = adherence / 2 if adherence is not None else None

    overall_score = None
    if (
        faithfulness is not None
        and answer_relevancy is not None
        and document_relevancy is not None
        and adherence_norm is not None
    ):
        overall_score = (
            0.35 * answer_relevancy
            + 0.25 * faithfulness
            + 0.20 * adherence_norm
            + 0.20 * document_relevancy
        )

    return {
        "question": row["question"],
        "gold_answer": row["gold_answer"],
        "model_answer": row["model_answer"],
        "answer_relevancy": answer_relevancy,
        "faithfulness": faithfulness,
        "adherence": adherence,
        "document_relevancy": document_relevancy,
        "overall_score": overall_score,
        "faithfulness_reason": faith_reason,
        "answer_relevancy_reason": ans_reason,
        "document_relevancy_reason": doc_reason,
        "adherence_reason": adh_reason,
    }


async def main_async():
    records = load_data()[:1]  # test first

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