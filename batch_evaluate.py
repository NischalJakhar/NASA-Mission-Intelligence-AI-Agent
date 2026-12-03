#!/usr/bin/env python3
"""
Batch evaluation of the NASA RAG system.

Loads the test questions in evaluation_dataset.txt (or a .json file), runs each
one end to end (retrieve -> build context -> LLM answer -> RAGAS metrics) and
prints a summary per question plus aggregate statistics per metric.

Usage:
    python batch_evaluate.py                         # uses evaluation_dataset.txt
    python batch_evaluate.py --use-mission-filter    # restrict retrieval to each question's mission
    python batch_evaluate.py --dry-run               # only check that the dataset loads
"""

import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import llm_client
import rag_client
import ragas_evaluator

REQUIRED_FIELDS = ("id", "question")
KNOWN_FIELDS = {"id", "category", "mission", "question", "expected",
                "reference_context", "source"}


# ---------------------------------------------------------------- dataset

def _parse_txt_dataset(text: str) -> List[Dict[str, str]]:
    """Parse the "---"-separated record format used by evaluation_dataset.txt."""
    records, current, last_field = [], {}, None

    def flush():
        if current:
            records.append({k: v.strip() for k, v in current.items()})

    for line_number, raw in enumerate(text.splitlines(), start=1):
        line = raw.rstrip()
        if line.strip() == "---":
            flush()
            current, last_field = {}, None
        elif not line.strip() or line.lstrip().startswith("#"):
            continue
        elif raw[:1].isspace() and last_field:
            current[last_field] += "\n" + line.strip()     # continuation line
        elif ":" in line:
            name, value = line.split(":", 1)
            name = name.strip().lower()
            if name not in KNOWN_FIELDS:
                raise ValueError(f"line {line_number}: unknown field '{name}'")
            current[name] = value.strip()
            last_field = name
        else:
            raise ValueError(f"line {line_number}: expected 'FIELD: value', got: {line[:60]}")
    flush()
    return records


def load_dataset(path: str) -> List[Dict[str, str]]:
    """Load and validate test questions from a .txt (record format) or .json file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    text = file_path.read_text(encoding="utf-8")

    if file_path.suffix.lower() == ".json":
        data = json.loads(text)
        if isinstance(data, dict):
            data = data.get("questions", [])
        records = [{str(k).lower(): str(v) for k, v in item.items()} for item in data]
    else:
        records = _parse_txt_dataset(text)

    if not records:
        raise ValueError(f"No questions found in {path}")
    seen_ids = set()
    for i, record in enumerate(records, start=1):
        missing = [f for f in REQUIRED_FIELDS if not record.get(f)]
        if missing:
            raise ValueError(f"Record {i} is missing {', '.join(missing)}")
        if record["id"] in seen_ids:
            raise ValueError(f"Duplicate id {record['id']}")
        seen_ids.add(record["id"])
    return records


# ---------------------------------------------------------------- evaluation

def pick_backend(chroma_dir: str, collection_name: str) -> Dict[str, str]:
    """Use the given backend, or the first one discovered in the project folder."""
    if chroma_dir and collection_name:
        return {"directory": chroma_dir, "collection_name": collection_name}
    backends = {k: v for k, v in rag_client.discover_chroma_backends().items()
                if v.get("collection_name")}
    if not backends:
        raise RuntimeError("No ChromaDB collection found. Run embedding_pipeline.py first.")
    return next(iter(backends.values()))


def evaluate_question(record: Dict[str, str], collection, args) -> Dict:
    """Run one question through the full RAG flow and score it."""
    started = time.time()
    mission = record.get("mission") if args.use_mission_filter else None

    results = rag_client.retrieve_documents(collection, record["question"],
                                            n_results=args.n_results, mission_filter=mission)
    documents = results["documents"][0] if results else []
    metadatas = results["metadatas"][0] if results else []
    context = rag_client.format_context(documents, metadatas)

    answer = llm_client.generate_response(args.openai_key, record["question"], context, [],
                                          model=args.model)

    reference_contexts = [record["reference_context"]] if record.get("reference_context") else None
    scores = ragas_evaluator.evaluate_response_quality(
        record["question"], answer, documents,
        reference=record.get("expected"),
        reference_contexts=reference_contexts,
    )

    return {
        "id": record["id"],
        "category": record.get("category", ""),
        "mission": record.get("mission", ""),
        "question": record["question"],
        "expected": record.get("expected", ""),
        "answer": answer,
        "retrieved_sources": [f"{m.get('mission')}/{m.get('source')}#{m.get('chunk_index')}"
                              for m in metadatas],
        "retrieved_missions": sorted({m.get("mission", "") for m in metadatas}),
        "scores": {k: v for k, v in scores.items() if isinstance(v, (int, float))},
        "warnings": scores.get("warnings") or scores.get("error") or "",
        "seconds": round(time.time() - started, 1),
    }


def aggregate(results: List[Dict]) -> Dict[str, Dict[str, float]]:
    """Mean / median / min / max / std of every metric across questions."""
    metric_names = sorted({m for r in results for m in r["scores"]})
    summary = {}
    for name in metric_names:
        values = [r["scores"][name] for r in results if name in r["scores"]]
        summary[name] = {
            "n": len(values),
            "mean": round(statistics.mean(values), 4),
            "median": round(statistics.median(values), 4),
            "min": round(min(values), 4),
            "max": round(max(values), 4),
            "std": round(statistics.stdev(values), 4) if len(values) > 1 else 0.0,
        }
    return summary


def print_report(results: List[Dict], summary: Dict) -> None:
    metric_names = list(summary)
    short = {"response_relevancy": "relev", "faithfulness": "faith", "bleu_score": "bleu",
             "rouge_score": "rouge", "context_precision": "c_prec"}

    print("\n" + "=" * 100)
    print("PER-QUESTION RESULTS")
    print("=" * 100)
    header = f"{'ID':<5}{'Category':<19}{'Mission':<12}" + "".join(
        f"{short.get(m, m)[:7]:>8}" for m in metric_names)
    print(header)
    print("-" * len(header))
    for r in results:
        row = f"{r['id']:<5}{r['category'][:18]:<19}{r['mission'][:11]:<12}"
        for m in metric_names:
            value = r["scores"].get(m)
            row += f"{value:>8.3f}" if value is not None else f"{'-':>8}"
        print(row)
        if r["warnings"]:
            print(f"     note: {r['warnings'][:150]}")

    print("\n" + "=" * 100)
    print("AGGREGATE BY METRIC")
    print("=" * 100)
    print(f"{'Metric':<22}{'n':>4}{'mean':>9}{'median':>9}{'min':>9}{'max':>9}{'std':>9}")
    for name, s in summary.items():
        print(f"{name:<22}{s['n']:>4}{s['mean']:>9.3f}{s['median']:>9.3f}"
              f"{s['min']:>9.3f}{s['max']:>9.3f}{s['std']:>9.3f}")

    categories = sorted({r["category"] for r in results})
    if len(categories) > 1 and summary:
        print("\nMean by category:")
        for category in categories:
            group = [r for r in results if r["category"] == category]
            parts = []
            for name in metric_names:
                vals = [r["scores"][name] for r in group if name in r["scores"]]
                if vals:
                    parts.append(f"{short.get(name, name)}={statistics.mean(vals):.3f}")
            print(f"  {category:<18} ({len(group)}q) " + "  ".join(parts))


def main():
    parser = argparse.ArgumentParser(description="Batch-evaluate the NASA RAG system with RAGAS")
    parser.add_argument("--dataset", default="evaluation_dataset.txt",
                        help="Test questions (.txt record format or .json)")
    parser.add_argument("--chroma-dir", help="ChromaDB directory (default: auto-discover)")
    parser.add_argument("--collection-name", help="Collection name (default: auto-discover)")
    parser.add_argument("--n-results", type=int, default=3, help="Chunks to retrieve per question (top-k)")
    parser.add_argument("--model", default="gpt-4.1-mini", help="OpenAI chat model for answers")
    parser.add_argument("--use-mission-filter", action="store_true",
                        help="Restrict retrieval to each question's MISSION")
    parser.add_argument("--limit", type=int, help="Only evaluate the first N questions")
    parser.add_argument("--output-dir", default="evaluation_results", help="Where to save JSON/CSV results")
    parser.add_argument("--openai-key", default=os.getenv("OPENAI_API_KEY"),
                        help="OpenAI API key (defaults to OPENAI_API_KEY)")
    parser.add_argument("--dry-run", action="store_true", help="Only load and validate the dataset")
    args = parser.parse_args()

    try:
        records = load_dataset(args.dataset)
    except Exception as e:
        sys.exit(f"Could not load dataset: {e}")
    if args.limit:
        records = records[:args.limit]

    categories = sorted({r.get("category", "") for r in records})
    print(f"Loaded {len(records)} questions from {args.dataset} (categories: {', '.join(categories)})")
    if args.dry_run:
        for r in records:
            print(f"  {r['id']:<4} [{r.get('category', '')}/{r.get('mission', '')}] {r['question']}")
        return

    if not args.openai_key:
        sys.exit("No OpenAI API key: pass --openai-key or set OPENAI_API_KEY")
    os.environ.setdefault("CHROMA_OPENAI_API_KEY", args.openai_key)

    backend = pick_backend(args.chroma_dir, args.collection_name)
    collection, ok, error = rag_client.initialize_rag_system(backend["directory"], backend["collection_name"])
    if not ok:
        sys.exit(f"Could not open ChromaDB collection: {error}")
    print(f"Collection: {backend['collection_name']} in {backend['directory']} ({collection.count()} chunks)")
    print(f"Model: {args.model} | top-k: {args.n_results} | mission filter: {args.use_mission_filter}\n")

    results = []
    for i, record in enumerate(records, start=1):
        print(f"[{i}/{len(records)}] {record['id']}: {record['question']}")
        try:
            result = evaluate_question(record, collection, args)
        except Exception as e:
            print(f"     failed: {e}")
            result = {"id": record["id"], "category": record.get("category", ""),
                      "mission": record.get("mission", ""), "question": record["question"],
                      "answer": "", "scores": {}, "warnings": f"failed: {e}"}
        results.append(result)

    summary = aggregate(results)
    print_report(results, summary)

    # Save full results (answers included) for the project report
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"batch_results_{stamp}.json"
    json_path.write_text(json.dumps({
        "run": {"timestamp": stamp, "dataset": args.dataset, "model": args.model,
                "n_results": args.n_results, "mission_filter": args.use_mission_filter,
                "collection": backend["collection_name"]},
        "aggregate": summary,
        "results": results,
    }, indent=2), encoding="utf-8")
    try:
        import pandas as pd
        rows = [{"id": r["id"], "category": r["category"], "mission": r["mission"],
                 "question": r["question"], **r["scores"], "answer": r.get("answer", "")}
                for r in results]
        pd.DataFrame(rows).to_csv(out_dir / f"batch_results_{stamp}.csv", index=False)
    except Exception as e:
        print(f"(CSV not written: {e})")
    print(f"\nSaved detailed results to {json_path}")


if __name__ == "__main__":
    main()