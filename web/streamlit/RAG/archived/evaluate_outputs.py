import json
import os
import anthropic
import pandas as pd
from sentence_transformers import SentenceTransformer, util

judge_client = anthropic.Anthropic(
    api_key=os.environ["ANTHROPIC_API_KEY"]
)

INPUT_FILE = "rag_eval_dataset.json"

model = SentenceTransformer("all-MiniLM-L6-v2")


def load_data():
    with open(INPUT_FILE, "r") as f:
        return json.load(f)


def compute_answer_relevancy(records):

    scores = []

    for row in records:
        gold = row["gold_answer"]
        pred = row["model_answer"]

        emb_gold = model.encode(gold, convert_to_tensor=True)
        emb_pred = model.encode(pred, convert_to_tensor=True)

        similarity = util.cos_sim(emb_gold, emb_pred).item()

        scores.append(similarity)

    return scores

def flatten_context(row):
    if "retrieved_contexts" in row and row["retrieved_contexts"]:
        return "\n\n".join(row["retrieved_contexts"])

    if "chunks" in row and row["chunks"]:
        if isinstance(row["chunks"][0], dict):
            return "\n\n".join(chunk.get("text", "") for chunk in row["chunks"])
        return "\n\n".join(str(x) for x in row["chunks"])

    return ""


def judge_faithfulness(question, model_answer, context):
    prompt = f"""
You are evaluating a RAG system answer.

Question:
{question}

Retrieved Context:
{context}

Model Answer:
{model_answer}

Score the answer for faithfulness to the retrieved context only.

Rubric:
0 = The answer is unsupported or contradicts the context.
1 = The answer is partially supported, but includes unsupported claims or overreach.
2 = The answer is fully supported by the context.

Return ONLY a single number: 0, 1, or 2.
""".strip()

    response = judge_client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=10,
        messages=[{"role": "user", "content": prompt}],
    )

    text = response.content[0].text.strip()

    if text not in {"0", "1", "2"}:
        return None

    return int(text)


def compute_faithfulness(records):
    scores = []

    for i, row in enumerate(records, start=1):
        question = row["question"]
        model_answer = row["model_answer"]
        context = flatten_context(row)

        print(f"Scoring faithfulness for Q{i}/{len(records)}...")

        score = judge_faithfulness(question, model_answer, context)
        scores.append(score)

    return scores

def judge_adherence(question, model_answer):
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

    response = judge_client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=10,
        messages=[{"role": "user", "content": prompt}],
    )

    text = response.content[0].text.strip()

    if text not in {"0", "1", "2"}:
        return None

    return int(text)
    
def compute_adherence(records):
    scores = []

    for i, row in enumerate(records, start=1):
        question = row["question"]
        model_answer = row["model_answer"]

        print(f"Scoring adherence for Q{i}/{len(records)}...")

        score = judge_adherence(question, model_answer)
        scores.append(score)

    return scores

def judge_document_relevancy(question, context):
    prompt = f"""
You are evaluating a RAG system's retrieval quality.

Question:
{question}

Retrieved Context:
{context}

Determine whether the retrieved context contains the information needed to answer the question.

Rubric:
0 = The retrieved context is irrelevant or does not contain the needed information.
1 = The retrieved context is somewhat relevant, but incomplete, noisy, or only partially useful.
2 = The retrieved context is clearly relevant and contains the information needed to answer the question.

Return ONLY a single number: 0, 1, or 2.
""".strip()

    response = judge_client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=10,
        messages=[{"role": "user", "content": prompt}],
    )

    text = response.content[0].text.strip()

    if text not in {"0", "1", "2"}:
        return None

    return int(text)
    
def compute_document_relevancy(records):
    scores = []

    for i, row in enumerate(records, start=1):
        question = row["question"]
        context = flatten_context(row)

        print(f"Scoring document relevancy for Q{i}/{len(records)}...")

        score = judge_document_relevancy(question, context)
        scores.append(score)

    return scores
    
def main():
    records = load_data()[:3]   # keep small while testing

    answer_rel_scores = compute_answer_relevancy(records)
    faithfulness_scores = compute_faithfulness(records)
    adherence_scores = compute_adherence(records)
    document_relevancy_scores = compute_document_relevancy(records)

    rows = []
    for i, row in enumerate(records):
        answer_rel = answer_rel_scores[i]
        faith = faithfulness_scores[i]
        adhere = adherence_scores[i]
        doc_rel = document_relevancy_scores[i]

        faith_norm = faith / 2 if faith is not None else None
        adhere_norm = adhere / 2 if adhere is not None else None
        doc_rel_norm = doc_rel / 2 if doc_rel is not None else None

        overall_score = None
        if (
            faith_norm is not None
            and adhere_norm is not None
            and doc_rel_norm is not None
        ):
            overall_score = (
                0.35 * answer_rel +
                0.25 * faith_norm +
                0.20 * adhere_norm +
                0.20 * doc_rel_norm
            )

        rows.append({
            "question": row["question"],
            "gold_answer": row["gold_answer"],
            "model_answer": row["model_answer"],
            "answer_relevancy": answer_rel,
            "faithfulness": faith,
            "adherence": adhere,
            "document_relevancy": doc_rel,
            "overall_score": overall_score,
        })

    df = pd.DataFrame(rows)
    df.to_csv("eval_results.csv", index=False)

    print("\nMetric Summary")
    print("--------------")
    print(f"Answer Relevancy Avg: {df['answer_relevancy'].mean():.3f}")

    valid_faith = df["faithfulness"].dropna()
    if not valid_faith.empty:
        print(f"Faithfulness Avg: {valid_faith.mean():.3f} / 2")
    else:
        print("Faithfulness Avg: no valid scores")

    valid_adherence = df["adherence"].dropna()
    if not valid_adherence.empty:
        print(f"Adherence Avg: {valid_adherence.mean():.3f} / 2")
    else:
        print("Adherence Avg: no valid scores")

    valid_doc_rel = df["document_relevancy"].dropna()
    if not valid_doc_rel.empty:
        print(f"Document Relevancy Avg: {valid_doc_rel.mean():.3f} / 2")
    else:
        print("Document Relevancy Avg: no valid scores")

    valid_overall = df["overall_score"].dropna()
    if not valid_overall.empty:
        print(f"Overall Score Avg: {valid_overall.mean():.3f}")
    else:
        print("Overall Score Avg: no valid scores")

    print("\nSaved per-question results to eval_results.csv")


if __name__ == "__main__":
    main()