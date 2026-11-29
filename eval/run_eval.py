import argparse
import json
import time
import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import answer_correctness, context_precision, faithfulness

# Hide harmless v1.0 deprecation warnings in terminal output
warnings.filterwarnings("ignore", category=DeprecationWarning)

load_dotenv()


def query_chatbot(base_url: str, question: str) -> dict:
    """Call the /query endpoint and measure how fast it responds."""
    start = time.time()
    try:
        resp = requests.post(
            f"{base_url.rstrip('/')}/query",
            json={"question": question},
            timeout=60,
        )
        latency = round(time.time() - start, 2)
        if resp.status_code != 200:
            return {
                "answer": f"HTTP {resp.status_code}: {resp.text}",
                "contexts": [],
                "docs": [],
                "answer_mode": "error",
                "latency_sec": latency,
            }
        data = resp.json()
        chunks = data.get("retrieved_chunks", [])
        return {
            "answer": data.get("answer", ""),
            "contexts": [c.get("text", "") for c in chunks],
            "docs": [c.get("source_doc", "") for c in chunks],
            "answer_mode": data.get("answer_mode", "n/a"),
            "latency_sec": latency,
        }
    except Exception as e:
        return {
            "answer": f"ERROR: {e}",
            "contexts": [],
            "docs": [],
            "answer_mode": "error",
            "latency_sec": round(time.time() - start, 2),
        }


def main():
    parser = argparse.ArgumentParser(description="Run RAGAS eval on rag-core")
    parser.add_argument("--tag", default="baseline", help="Label for this run (e.g. baseline_phase1, after_hybrid)")
    parser.add_argument("--url", default="https://rag-core-1.onrender.com", help="Backend base URL")
    parser.add_argument("--limit", type=int, default=0, help="Optional: test only first N questions")
    parser.add_argument("--model", default="openai/gpt-oss-20b", help="Groq judge model for RAGAS")
    args = parser.parse_args()

    questions_path = Path(__file__).parent / "questions.json"
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    if args.limit > 0:
        questions = questions[: args.limit]

    print(f"\n=== Running eval [{args.tag}] against {args.url} ({len(questions)} questions) ===\n")

    samples = []
    meta_rows = []

    for i, item in enumerate(questions, start=1):
        q = item["question"]
        expected_doc = item["expected_doc"]
        print(f"[{i}/{len(questions)}] Asking: {q[:65]}...")

        res = query_chatbot(args.url, q)

        # Deterministic check: did expected_doc appear in the top-5 retrieved chunks?
        if expected_doc == "none":
            retrieval_hit = None
        else:
            retrieval_hit = int(expected_doc in res["docs"])

        samples.append(
            SingleTurnSample(
                user_input=q,
                retrieved_contexts=res["contexts"] or ["No context retrieved."],
                response=res["answer"],
                reference=item["expected_answer"],
            )
        )
        meta_rows.append(
            {
                "id": item["id"],
                "difficulty": item["difficulty"],
                "expected_doc": expected_doc,
                "retrieved_docs": ", ".join(res["docs"]),
                "retrieval_hit": retrieval_hit,
                "answer_mode": res["answer_mode"],
                "latency_sec": res["latency_sec"],
            }
        )

    print("\n=== Scoring answers with RAGAS (Groq + local embeddings)... ===\n")

    evaluator_llm = LangchainLLMWrapper(
        ChatGroq(
            model=args.model,
            temperature=0,
            max_tokens=2048,
            reasoning_effort="low",
            request_timeout=60,
        )
    )
    evaluator_embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    )

    dataset = EvaluationDataset(samples=samples)

    # Free Groq tier: 1 worker + low reasoning keeps tokens/min under the limit
    ragas_result = evaluate(
        dataset=dataset,
        metrics=[context_precision, faithfulness, answer_correctness],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        run_config=RunConfig(max_workers=1, timeout=90, max_retries=6, max_wait=20),
    )

    scores_df = ragas_result.to_pandas()
    meta_df = pd.DataFrame(meta_rows)
    full_df = pd.concat([meta_df, scores_df], axis=1)

    out_csv = Path(__file__).parent / f"results_{args.tag}.csv"
    full_df.to_csv(out_csv, index=False)

    # Compute summary averages
    hit_series = full_df["retrieval_hit"].dropna()
    summary = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "tag": args.tag,
        "url": args.url,
        "num_questions": len(full_df),
        "retrieval_hit_rate": round(float(hit_series.mean()), 4) if len(hit_series) else None,
        "avg_latency_sec": round(float(full_df["latency_sec"].mean()), 2),
        "context_precision": round(float(full_df["context_precision"].mean()), 4),
        "faithfulness": round(float(full_df["faithfulness"].mean()), 4),
        "answer_correctness": round(float(full_df["answer_correctness"].mean()), 4),
    }

    history_path = Path(__file__).parent / "history.csv"
    summary_df = pd.DataFrame([summary])
    if history_path.exists():
        history_df = pd.concat([pd.read_csv(history_path), summary_df], ignore_index=True)
    else:
        history_df = summary_df
    history_df.to_csv(history_path, index=False)

    print("\n=== SUMMARY ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"\nSaved detailed results -> {out_csv.name}")
    print(f"Updated history log    -> {history_path.name}\n")


if __name__ == "__main__":
    main()