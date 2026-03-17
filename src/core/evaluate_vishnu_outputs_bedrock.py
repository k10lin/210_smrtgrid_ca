import json
import asyncio
import pandas as pd
import boto3

INPUT_FILE = "vishnu_eval_dataset.json"
OUTPUT_FILE = "vishnu_eval_results_bedrock.csv"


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

async def evaluate_records(records):
    """
    Asynchronously evaluate a list of already-transformed records.

    Expected input format for each record:
    {
        "record_id": "...",              # optional
        "question": "...",               # required
        "model_answer": "...",           # required
        "retrieved_contexts": ["...", ...]  # optional but recommended
    }

    Returns:
        list[dict]: one scored result per input record
    """
    results = []

    for i, row in enumerate(records, start=1):
        print(f"Scoring record {i}/{len(records)}...")
        result = await score_row(row)
        results.append(result)

    return results


def evaluate_records_sync(records):
    """
    Synchronous wrapper so other code can call:
        results = evaluate_records_sync(records)
    """
    return asyncio.run(evaluate_records(records))

def load_data():
    with open(INPUT_FILE, "r") as f:
        return json.load(f)


def extract_json_score(text: str):
    try:
        data = json.loads(text)
        return data.get("score", None), data.get("reason", "")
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
- 1.0 = every important claim is supported by the retrieved context
- 0.5 = partially supported, but includes unsupported or vague claims
- 0.0 = largely unsupported by the retrieved context

Return ONLY valid JSON:
{{"score": 0.0, "reason": "brief explanation"}}
""".strip()

    text = judge.ask(prompt)
    score, reason = extract_json_score(text)
    return float(score) if score is not None else None, reason


async def judge_document_relevancy(question, contexts):
    context_text = "\n\n".join(contexts) if contexts else "(no retrieved context provided)"

    prompt = f"""
You are evaluating retrieved document relevance for a RAG system.

Question:
{question}

Retrieved Context:
{context_text}

Score from 0.0 to 1.0:
- 1.0 = the retrieved context is highly relevant and contains the information needed
- 0.5 = somewhat relevant but incomplete, noisy, or missing key information
- 0.0 = mostly irrelevant to the question

Return ONLY valid JSON:
{{"score": 0.0, "reason": "brief explanation"}}
""".strip()

    text = judge.ask(prompt)
    score, reason = extract_json_score(text)
    return float(score) if score is not None else None, reason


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
1 = Mostly on-topic, but includes noticeable drift or unnecessary speculation.
2 = Fully adherent: stays focused on the question and intended project domain.

Return ONLY valid JSON:
{{"score": 0, "reason": "brief explanation"}}
""".strip()

    text = judge.ask(prompt)
    score, reason = extract_json_score(text)

    try:
        score = int(score)
        if score not in {0, 1, 2}:
            return None, f"Invalid adherence score: {text}"
        return score, reason
    except Exception:
        return None, f"Could not parse adherence response: {text}"


async def score_row(row):
    contexts = row.get("retrieved_contexts", [])

    faithfulness, faith_reason = await judge_faithfulness(
        row["question"],
        contexts,
        row["model_answer"],
    )

    document_relevancy, doc_reason = await judge_document_relevancy(
        row["question"],
        contexts,
    )

    adherence, adh_reason = await judge_adherence(
        row["question"],
        row["model_answer"],
    )

    adherence_norm = adherence / 2 if adherence is not None else None

    overall_score = None
    if (
        faithfulness is not None
        and document_relevancy is not None
        and adherence_norm is not None
    ):
        overall_score = (
            0.4 * faithfulness
            + 0.3 * document_relevancy
            + 0.3 * adherence_norm
        )

    return {
        "record_id": row.get("record_id", ""),
        "question": row["question"],
        "model_answer": row["model_answer"],
        "faithfulness": faithfulness,
        "document_relevancy": document_relevancy,
        "adherence": adherence,
        "overall_score": overall_score,
        "faithfulness_reason": faith_reason,
        "document_relevancy_reason": doc_reason,
        "adherence_reason": adh_reason,
    }

async def evaluate_records(records):
    """
    Asynchronously evaluate a list of already-transformed records.

    Expected input format for each record:
    {
        "record_id": "...",              # optional
        "question": "...",               # required
        "model_answer": "...",           # required
        "retrieved_contexts": ["...", ...]  # optional but recommended
    }

    Returns:
        list[dict]: one scored result per input record
    """
    results = []

    for i, row in enumerate(records, start=1):
        print(f"Scoring record {i}/{len(records)}...")
        result = await score_row(row)
        results.append(result)

    return results


def evaluate_records_sync(records):
    """
    Synchronous wrapper so other code can call:
        results = evaluate_records_sync(records)
    """
    return asyncio.run(evaluate_records(records))

def transform_dynamo_item(item):
    """
    Convert a raw DynamoDB item into evaluator format.
    """
    retrieved_contexts = []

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

def evaluate_dynamo_items_sync(items):
    """
    Accept raw DynamoDB Final_state_logging items directly.
    """
    records = [transform_dynamo_item(item) for item in items]
    return evaluate_records_sync(records)

async def main_async():
    REGION = "us-east-1"
    TABLE_NAME = "Final_state_logging"
    OUTPUT_FILE = "vishnu_eval_results_bedrock.csv"
    LIMIT = 10  # change later if you want more rows

    dynamodb = boto3.resource("dynamodb", region_name=REGION)
    table = dynamodb.Table(TABLE_NAME)

    print(f"Approximate item count in table: {table.item_count}")

    items = []

    response = table.scan(Limit=LIMIT)
    items.extend(response.get("Items", []))

    while "LastEvaluatedKey" in response and len(items) < LIMIT:
        response = table.scan(
            ExclusiveStartKey=response["LastEvaluatedKey"],
            Limit=LIMIT
        )
        items.extend(response.get("Items", []))

    items = items[:LIMIT]

    print(f"Number of items pulled: {len(items)}")

    if not items:
        print(f"No items found in {TABLE_NAME}.")
        return

    records = [transform_dynamo_item(item) for item in items]
    rows = await evaluate_records(records)

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_FILE, index=False)

    print("\nMetric Summary")
    print("--------------")

    if "faithfulness" in df.columns:
        print(f"Faithfulness Avg: {df['faithfulness'].mean():.3f}")

    if "document_relevancy" in df.columns:
        print(f"Document Relevancy Avg: {df['document_relevancy'].mean():.3f}")

    if "adherence" in df.columns:
        valid_adherence = df["adherence"].dropna()
        if not valid_adherence.empty:
            print(f"Adherence Avg: {valid_adherence.mean():.3f} / 2")
        else:
            print("Adherence Avg: no valid scores")

    if "overall_score" in df.columns:
        valid_overall = df["overall_score"].dropna()
        if not valid_overall.empty:
            print(f"Overall Score Avg: {valid_overall.mean():.3f}")
        else:
            print("Overall Score Avg: no valid scores")

    print(f"\nSaved per-record results to {OUTPUT_FILE}")


if __name__ == "__main__":
    asyncio.run(main_async())