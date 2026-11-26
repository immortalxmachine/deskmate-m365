"""Evaluate DeskMate on the hand-written question set (eval/questions.jsonl).

Metrics
- Retrieval (provider-independent): hit-rate@1/3/5 and MRR — is the expected
  article among the top-k retrieved chunks?
- Per provider x prompt version:
    keyword_recall     share of expected key terms found in the answer (cheap correctness proxy)
    citation_accuracy  answer cites a passage that comes from the expected article
    refusal_rate       answers that said "I'll raise a ticket"
    out_of_scope_refusal_rate  share of 10 off-topic questions (eval/out_of_scope.jsonl) correctly refused
    judge_correctness / judge_groundedness   1-5 scores from an LLM judge with a rubric (prompts/judge.md)
    latency            wall-clock ms per answer (p50 / mean)
Providers that can't be constructed (no keys / server) are recorded as "not run". Nothing is invented.

Run:  python -m eval.run_eval --providers mock,hf,ollama,azure,bedrock --prompts v1,v2 --judge hf
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

from deskmate.config import ROOT, get_settings
from deskmate.ingest.build_index import build_index
from deskmate.ingest.loader import clean_markdown
from deskmate.llm.embeddings import get_embedder
from deskmate.llm.providers import get_provider
from deskmate.prompts import load_prompt
from deskmate.rag.chain import DeskMate
from deskmate.rag.vectorstore import VectorStore

EVAL_DIR = ROOT / "eval"


def load_questions(path: Path = EVAL_DIR / "questions.jsonl", limit: int | None = None) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def retrieval_metrics(bot: DeskMate, questions: list[dict], k_values=(1, 3, 5)) -> dict:
    """Hit-rate@k and Mean Reciprocal Rank over article files."""
    hits = {k: 0 for k in k_values}
    reciprocal_ranks = []
    for q in questions:
        files = [chunk.file for chunk, _ in bot.retrieve(q["question"], max(k_values))]
        for k in k_values:
            hits[k] += q["expected_file"] in files[:k]
        rank = files.index(q["expected_file"]) + 1 if q["expected_file"] in files else None
        reciprocal_ranks.append(1 / rank if rank else 0.0)
    n = len(questions)
    result = {f"hit@{k}": round(hits[k] / n, 3) for k in k_values}
    result["mrr"] = round(sum(reciprocal_ranks) / n, 3)
    return result


def keyword_recall(answer: str, keywords: list[str]) -> float:
    text = answer.lower()
    return sum(kw.lower() in text for kw in keywords) / len(keywords)


def cites_expected(answer: str, hits, expected_file: str) -> bool:
    """True if any [n] in the answer points at a passage from the expected article."""
    for n in {int(x) for x in re.findall(r"\[(\d+)\]", answer)}:
        if 1 <= n <= len(hits) and hits[n - 1][0].file == expected_file:
            return True
    return False


def judge(judge_provider, question: str, reference: str, answer: str) -> dict | None:
    """Ask the judge LLM for 1-5 correctness/groundedness scores. Returns None if unparsable."""
    messages = [
        {"role": "system", "content": load_prompt("judge")},
        {"role": "user", "content": f"Question:\n{question}\n\nReference article excerpt:\n{reference}\n\nAnswer:\n{answer}"},
    ]
    reply = judge_provider.chat(messages)
    match = re.search(r"\{.*?\}", reply, re.S)
    try:
        scores = json.loads(match.group(0))
        return {k: max(1, min(5, int(scores[k]))) for k in ("correctness", "groundedness")}
    except (AttributeError, KeyError, ValueError, TypeError):
        return None


def try_provider(name: str, cache: dict):
    """Build a provider once; return (provider, None) or (None, reason)."""
    if name in cache:
        return cache[name], None
    try:
        provider = get_provider(name)
        if name == "ollama":  # constructing doesn't contact the server, so probe it
            import requests

            requests.get(f"{provider.host}/api/tags", timeout=3).raise_for_status()
        if name == "bedrock":  # boto3 builds a client without credentials and only fails on the first call
            import boto3

            if boto3.Session().get_credentials() is None:
                raise RuntimeError("no AWS credentials configured")
        cache[name] = provider
        return provider, None
    except Exception as error:  # missing env var, missing package, server down...
        return None, f"{type(error).__name__}: {str(error)[:120]}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--providers", default="mock,hf,ollama,azure,bedrock")
    parser.add_argument("--prompts", default="v1,v2")
    parser.add_argument("--judge", default="hf", help="provider used as LLM judge ('none' to skip)")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=str(EVAL_DIR / "metrics.json"))
    parser.add_argument("--merge", action="store_true", help="keep runs already in --out for providers not re-run")
    parser.add_argument("--rejudge", action="store_true", help="only score saved answers that have no judge verdict yet")
    args = parser.parse_args()

    settings = get_settings()
    # Build LLM providers *before* the embedder: on low-memory machines loading the big model first
    # avoids Windows "paging file too small" errors.
    cache: dict = {}
    judge_provider, judge_reason = (None, "disabled") if args.judge == "none" else try_provider(args.judge, cache)
    for name in args.providers.split(","):
        try_provider(name, cache)
    embedder = get_embedder(settings)
    store = VectorStore.load(settings.index_dir) if (settings.index_dir / "index.faiss").exists() else build_index(settings, embedder)
    questions = load_questions(limit=args.limit)
    out_of_scope = load_questions(EVAL_DIR / "out_of_scope.jsonl", limit=args.limit)
    references = {q["expected_file"]: clean_markdown((settings.raw_dir / q["expected_file"]).read_text(encoding="utf-8"))[:3000]
                  for q in questions}

    # Retrieval metrics only need the embedder + index (provider is irrelevant), so use the mock.
    retrieval = retrieval_metrics(DeskMate(get_provider("mock"), store, embedder, settings), questions)
    print("retrieval:", retrieval)

    out = Path(args.out)
    # --merge: start from the runs already saved, so a crashed/slow eval can resume where it stopped.
    previous = json.loads(out.read_text(encoding="utf-8")) if args.merge and out.exists() else {}
    runs = previous.get("runs", [])
    done = {(r["provider"], r.get("prompt")) for r in runs if r["status"] == "ok"}

    def save() -> None:
        """Write metrics.json after every run so nothing is lost if the process dies."""
        metrics = {
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "questions": len(questions),
            "question_set": "eval/questions.jsonl (hand-written from the source articles)",
            "out_of_scope_questions": len(out_of_scope),
            "min_score": settings.min_score,
            "embedder": embedder.name,
            "chunks": len(store.chunks),
            "top_k": settings.top_k,
            "retrieval": retrieval,
            "judge": {"provider": args.judge, "model": getattr(judge_provider, "model", None)} if judge_provider
            else previous.get("judge") or {"provider": args.judge, "status": "not run", "reason": judge_reason},
            "runs": runs,
        }
        out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    results_dir = EVAL_DIR / "results"
    results_dir.mkdir(exist_ok=True)

    if args.rejudge:
        # Judge any saved answers that have no score yet (e.g. the judge failed to load in a crashed attempt),
        # writing back after every answer so progress survives a crash.
        if judge_provider is None:
            raise SystemExit(f"judge not available: {judge_reason}")
        questions_by_id = {q["id"]: q for q in questions}
        for run in [r for r in runs if r["status"] == "ok"]:
            path = results_dir / f"{run['provider']}_{run['prompt']}.jsonl"
            rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
            for row in rows:
                if row.get("judge") is None and "judge_attempted" not in row:
                    q = questions_by_id[row["id"]]
                    row["judge"] = judge(judge_provider, q["question"], references[q["expected_file"]], row["answer"])
                    row["judge_attempted"] = True  # unparsable verdicts stay None and are not retried
                    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
                    print(f"[rejudge {run['provider']}/{run['prompt']}] {row['id']} -> {row['judge']}", flush=True)
            judged = [r["judge"] for r in rows if r.get("judge")]
            run["judge_correctness"] = round(statistics.mean(j["correctness"] for j in judged), 2) if judged else None
            run["judge_groundedness"] = round(statistics.mean(j["groundedness"] for j in judged), 2) if judged else None
            run["judged_n"] = len(judged)
            run["judge_model"] = judge_provider.model
            save()
        print(f"wrote {args.out}")
        return

    for name in args.providers.split(","):
        provider, reason = try_provider(name, cache)
        if provider is None:
            print(f"[{name}] not run - {reason}")
            if not any(r["provider"] == name and r["status"] == "ok" for r in runs):
                runs = [r for r in runs if r["provider"] != name]
                runs.append({"provider": name, "status": "not run", "reason": reason})
            save()
            continue
        for version in args.prompts.split(","):
            if (name, version) in done:
                print(f"[{name}/{version}] already in {out.name}, skipping")
                continue
            bot = DeskMate(provider, store, embedder, settings)
            # Per-question checkpoint: answers already in the .partial file are not recomputed after a crash.
            partial = results_dir / f"{name}_{version}.partial.jsonl"
            rows = [json.loads(x) for x in partial.read_text(encoding="utf-8").splitlines()] if partial.exists() else []
            finished = {r["id"] for r in rows}
            for i, q in enumerate(questions):
                if q["id"] in finished:
                    continue
                hits = bot.retrieve(q["question"])  # same hits the chain will use (deterministic)
                start = time.perf_counter()
                result = bot.ask(q["question"], session_id=f"eval-{q['id']}", prompt_version=version)
                latency = (time.perf_counter() - start) * 1000
                row = {
                    "id": q["id"],
                    "answer": result.answer,
                    "latency_ms": round(latency, 1),
                    "keyword_recall": keyword_recall(result.answer, q["keywords"]),
                    "cites_expected": cites_expected(result.answer, hits, q["expected_file"]),
                    "refused": result.needs_ticket,
                }
                if judge_provider is not None:
                    row["judge"] = judge(judge_provider, q["question"], references[q["expected_file"]], result.answer)
                rows.append(row)
                with partial.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"[{name}/{version}] {i + 1}/{len(questions)} {latency / 1000:.1f}s kw={row['keyword_recall']:.2f}", flush=True)

            # Out-of-scope questions: the correct behaviour is to refuse and offer a ticket.
            oos_refused = [bot.ask(q["question"], session_id=f"oos-{q['id']}", prompt_version=version).needs_ticket
                           for q in out_of_scope]

            judged = [r["judge"] for r in rows if r.get("judge")]
            latencies = [r["latency_ms"] for r in rows]
            run = {
                "provider": name,
                "model": provider.model,
                "prompt": version,
                "status": "ok",
                "n": len(rows),
                "keyword_recall": round(statistics.mean(r["keyword_recall"] for r in rows), 3),
                "citation_accuracy": round(sum(r["cites_expected"] for r in rows) / len(rows), 3),
                "refusal_rate": round(sum(r["refused"] for r in rows) / len(rows), 3),
                "judge_correctness": round(statistics.mean(j["correctness"] for j in judged), 2) if judged else None,
                "judge_groundedness": round(statistics.mean(j["groundedness"] for j in judged), 2) if judged else None,
                "judged_n": len(judged),
                "judge_model": getattr(judge_provider, "model", None),
                "out_of_scope_refusal_rate": round(sum(oos_refused) / len(oos_refused), 3) if oos_refused else None,
                "latency_ms_p50": round(statistics.median(latencies), 1),
                "latency_ms_mean": round(statistics.mean(latencies), 1),
            }
            runs = [r for r in runs if not (r["provider"] == name and r.get("prompt") in (version, None))] + [run]
            save()
            (results_dir / f"{name}_{version}.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
            partial.unlink()  # the complete results file replaces the checkpoint
            print(run)

    save()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
