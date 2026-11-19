#!/usr/bin/env python3
"""Prepare, judge, and summarize blind pairwise model comparisons.

The module deliberately consumes generated-response JSONL rather than loading a
training checkpoint.  Training and evaluation can therefore evolve separately.
Only the Python standard library is required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


VALID_VERDICTS = {"A", "B", "tie"}

# Read a JSONL experiment artifact and validate that every non-empty line is a JSON object.
def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number} is not valid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} must be a JSON object")
            rows.append(row)
    return rows

# Save experiment records as JSONL, one serializable dictionary per line.
def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


# Index generated responses by post_id and reject missing, empty, or duplicated model outputs.
def response_index(path: str | Path) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        post_id = row.get("post_id")
        response = row.get("response")
        if not isinstance(post_id, str) or not post_id:
            raise ValueError(f"{path}: every row needs a non-empty string post_id")
        if not isinstance(response, str) or not response.strip():
            raise ValueError(f"{path}: post_id={post_id!r} needs a non-empty string response")
        if post_id in indexed:
            raise ValueError(f"{path}: duplicate post_id={post_id!r}")
        indexed[post_id] = row
    return indexed

# Prefer the exact tokenizer length recorded during generation; use whitespace length only for mock tests.
def token_count(row: dict[str, Any]) -> int:
    """Use generator-provided tokenizer counts; fall back only for mock data."""
    count = row.get("response_tokens")
    if isinstance(count, int) and count >= 0:
        return count
    return len(str(row["response"]).split())


# Build the fixed, model-identity-free prompt shown to the LLM judge for one post-level comparison.
def judge_prompt(post: str, response_a: str, response_b: str) -> str:
    return f"""You are evaluating two anonymous candidate top-level Reddit comments.

        Given the subreddit post below, decide which response is more helpful, relevant, specific, clear, and appropriate.
        Do not reward verbosity by itself. Select a tie only when neither response is meaningfully better.
        Do not mention model names.

        POST:
        {post}

        RESPONSE A:
        {response_a}

        RESPONSE B:
        {response_b}

        Return exactly one JSON object with this schema:
        {{"verdict":"A"|"B"|"tie", "reason":"one concise sentence"}}"""


# Align two models on identical post_ids, randomize their displayed A/B positions, and create blind judge tasks
def make_comparisons(
    responses_a: str | Path,
    responses_b: str | Path,
    model_a: str,
    model_b: str,
    seed: int,
) -> list[dict[str, Any]]:
    a_rows, b_rows = response_index(responses_a), response_index(responses_b)
    if set(a_rows) != set(b_rows):
        only_a, only_b = sorted(set(a_rows) - set(b_rows)), sorted(set(b_rows) - set(a_rows))
        raise ValueError(
            "Response files must contain exactly the same post_ids. "
            f"only in A={only_a[:5]}, only in B={only_b[:5]}"
        )
    rng = random.Random(seed)
    comparisons: list[dict[str, Any]] = []
    for post_id in sorted(a_rows):
        a, b = a_rows[post_id], b_rows[post_id]
        post = a.get("post", b.get("post"))
        if not isinstance(post, str) or not post.strip():
            raise ValueError(
                f"post_id={post_id!r} needs a post field in at least one response file"
            )
        order = ["A", "B"]
        rng.shuffle(order)
        displayed = {"A": a, "B": b} if order == ["A", "B"] else {"A": b, "B": a}
        comparison_id = hashlib.sha256(
            f"{post_id}\0{model_a}\0{model_b}".encode("utf-8")
        ).hexdigest()[:16]
        comparisons.append(
            {
                "comparison_id": comparison_id,
                "post_id": post_id,
                "subreddit": a.get("subreddit", b.get("subreddit")),
                "post": post,
                "model_a": model_a,
                "model_b": model_b,
                "response_a": a["response"],
                "response_b": b["response"],
                "response_a_tokens": token_count(a),
                "response_b_tokens": token_count(b),
                "display_order": order,
                "displayed_response_a": displayed["A"]["response"],
                "displayed_response_b": displayed["B"]["response"],
                "judge_prompt": judge_prompt(post, displayed["A"]["response"], displayed["B"]["response"]),
            }
        )
    return comparisons

# Parse and validate the judge's required JSON response into one of A, B, or tie.
def parse_judge_response(content: str) -> tuple[str, str]:
    content = content.strip()
    if content.startswith("```"):
        content = content.strip("`").removeprefix("json").strip()
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        # Some otherwise compatible free endpoints prepend one short sentence.
        # Keep the strict schema, but recover the object rather than wasting a
        # limited request when that harmless formatting happens.
        start, end = content.find("{"), content.rfind("}")
        if start < 0 or end <= start:
            raise ValueError(f"Judge did not return JSON: {content[:200]!r}") from exc
        try:
            parsed = json.loads(content[start : end + 1])
        except json.JSONDecodeError as nested_exc:
            raise ValueError(f"Judge did not return JSON: {content[:200]!r}") from nested_exc
    verdict = parsed.get("verdict")
    if verdict not in VALID_VERDICTS:
        raise ValueError(f"Judge verdict must be one of {sorted(VALID_VERDICTS)}; got {verdict!r}")
    return verdict, str(parsed.get("reason", ""))


# Send one blind comparison to a configurable chat-completions judge and return its validated decision.
def call_chat_completions_judge(
    prompt: str,
    model: str,
    endpoint: str,
    api_key: str | None,
    api_key_header: str,
    api_key_prefix: str,
    use_json_mode: bool,
    extra_headers: dict[str, str],
) -> tuple[str, str, str]:
    """Call any provider exposing the common chat-completions request/response schema.

    ``endpoint`` is deliberately a full URL rather than a provider-specific base
    URL. This works with a hosted provider, an API gateway, or a local server.
    Providers with a different native schema require a small adapter instead of
    silently sending them an incompatible request.
    """
    request_body: dict[str, Any] = {
        "model": model,
        "temperature": 0,
        "messages": [{"role": "user", "content": prompt}],
    }
    if use_json_mode:
        request_body["response_format"] = {"type": "json_object"}
    payload = json.dumps(request_body).encode("utf-8")
    headers = {"Content-Type": "application/json", **extra_headers}
    if api_key:
        headers[api_key_header] = f"{api_key_prefix}{api_key}"
    request = urllib.request.Request(
        endpoint,
        data=payload,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Judge API returned HTTP {exc.code}: {exc.read().decode('utf-8')[:500]}") from exc
    content = data["choices"][0]["message"]["content"]
    verdict, reason = parse_judge_response(content)
    return verdict, reason, content


# Judge every blinded comparison, preserving one raw decision record per held-out post.
def run_judge(
    comparisons: list[dict[str, Any]],
    model: str,
    endpoint: str,
    api_key: str | None,
    api_key_header: str,
    api_key_prefix: str,
    use_json_mode: bool,
    extra_headers: dict[str, str],
) -> list[dict[str, Any]]:
    judgments = []
    for index, comparison in enumerate(comparisons, 1):
        verdict, reason, raw = call_chat_completions_judge(
            comparison["judge_prompt"],
            model,
            endpoint,
            api_key,
            api_key_header,
            api_key_prefix,
            use_json_mode,
            extra_headers,
        )
        judgments.append(
            {
                "comparison_id": comparison["comparison_id"],
                "judge_model": model,
                "judge_endpoint": endpoint,
                "verdict": verdict,
                "reason": reason,
                "raw_judge_response": raw,
            }
        )
        print(f"judged {index}/{len(comparisons)}", file=sys.stderr)
        time.sleep(0.05)
    return judgments


# Split text into word n-grams for lightweight diversity and repetition diagnostics.
def ngrams(text: str, n: int) -> list[tuple[str, ...]]:
    words = text.lower().split()
    return [tuple(words[i : i + n]) for i in range(max(0, len(words) - n + 1))]


# Compute corpus-level Distinct-2 and repeated-4-gram rate for one model's generated responses.
def diversity_metrics(texts: list[str]) -> dict[str, float]:
    grams = [gram for text in texts for gram in ngrams(text, 2)]
    all_four = [gram for text in texts for gram in ngrams(text, 4)]
    repeated_four = len(all_four) - len(set(all_four))
    return {
        "distinct_2": len(set(grams)) / len(grams) if grams else 0.0,
        "repetition_4gram_rate": repeated_four / len(all_four) if all_four else 0.0,
    }


# Estimate a 95% confidence interval for model A's win rate by resampling held-out posts.
def bootstrap_ci(rows: list[dict[str, Any]], seed: int, samples: int) -> list[float]:
    if not rows:
        return [0.0, 0.0]
    rng = random.Random(seed)
    values = []
    for _ in range(samples):
        draw = [rows[rng.randrange(len(rows))] for _ in rows]
        values.append(sum(row["winner"] == "a" for row in draw) / len(draw))
    values.sort()
    return [values[int(0.025 * (samples - 1))], values[int(0.975 * (samples - 1))]]


# Map anonymous A/B verdicts back to model identities and calculate all per-comparison and aggregate metrics.
def summarize(comparisons: list[dict[str, Any]], judgments: list[dict[str, Any]], seed: int, bootstrap_samples: int, length_match_relative: float) -> dict[str, Any]:
    judgment_by_id = {row.get("comparison_id"): row for row in judgments}
    if len(judgment_by_id) != len(judgments):
        raise ValueError("Judgment file contains duplicate comparison_id values")
    missing = [row["comparison_id"] for row in comparisons if row["comparison_id"] not in judgment_by_id]
    if missing:
        raise ValueError(f"Judgments missing {len(missing)} comparisons (first: {missing[:5]})")
    detailed = []
    for comparison in comparisons:
        judgment = judgment_by_id[comparison["comparison_id"]]
        verdict = judgment.get("verdict")
        if verdict not in VALID_VERDICTS:
            raise ValueError(f"Invalid verdict for {comparison['comparison_id']}: {verdict!r}")
        shown_a_is_model_a = comparison["display_order"] == ["A", "B"]
        if verdict == "tie":
            winner = "tie"
        elif (verdict == "A") == shown_a_is_model_a:
            winner = "a"
        else:
            winner = "b"
        a_len, b_len = comparison["response_a_tokens"], comparison["response_b_tokens"]
        detailed.append({**comparison, **judgment, "winner": winner, "length_matched": abs(a_len - b_len) <= length_match_relative * max(1, a_len, b_len)})
    n = len(detailed)
    a_name, b_name = detailed[0]["model_a"], detailed[0]["model_b"]
    a_texts, b_texts = [r["response_a"] for r in detailed], [r["response_b"] for r in detailed]
    matched = [r for r in detailed if r["length_matched"]]
    metrics = {
        "comparison": f"{a_name} vs {b_name}",
        "n_posts": n,
        f"win_rate_{a_name}": sum(r["winner"] == "a" for r in detailed) / n,
        f"win_rate_{b_name}": sum(r["winner"] == "b" for r in detailed) / n,
        "tie_rate": sum(r["winner"] == "tie" for r in detailed) / n,
        f"win_rate_{a_name}_95ci": bootstrap_ci(detailed, seed, bootstrap_samples),
        "length_matched_posts": len(matched),
        f"length_matched_win_rate_{a_name}": (sum(r["winner"] == "a" for r in matched) / len(matched) if matched else None),
        f"mean_length_{a_name}": statistics.mean(r["response_a_tokens"] for r in detailed),
        f"mean_length_{b_name}": statistics.mean(r["response_b_tokens"] for r in detailed),
        f"diversity_{a_name}": diversity_metrics(a_texts),
        f"diversity_{b_name}": diversity_metrics(b_texts),
    }
    return {"metrics": metrics, "per_post": detailed}


def parse_extra_headers(header_args: list[str]) -> dict[str, str]:
    """Parse repeatable ``Name: value`` CLI headers for provider-specific routing."""
    headers: dict[str, str] = {}
    for header in header_args:
        name, separator, value = header.partition(":")
        if not separator or not name.strip() or not value.strip():
            raise ValueError(f"Headers must use 'Name: value' syntax; got {header!r}")
        headers[name.strip()] = value.strip()
    return headers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare", help="blindly pair two response JSONL files")
    prepare.add_argument("--responses-a", required=True)
    prepare.add_argument("--responses-b", required=True)
    prepare.add_argument("--model-a", required=True)
    prepare.add_argument("--model-b", required=True)
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--seed", type=int, default=42)
    judge = subparsers.add_parser("judge", help="send prepared pairs to a non-Qwen chat-completions judge")
    judge.add_argument("--comparisons", required=True)
    judge.add_argument("--output", required=True)
    judge.add_argument("--judge-model", required=True)
    judge.add_argument(
        "--judge-endpoint",
        required=True,
        help="Full chat-completions URL, e.g. https://provider.example/v1/chat/completions",
    )
    judge.add_argument(
        "--api-key-env",
        help="Optional environment-variable name containing the provider API key",
    )
    judge.add_argument("--api-key-header", default="Authorization", help="Header name used for the API key")
    judge.add_argument("--api-key-prefix", default="Bearer ", help="Text prepended to the API key in that header")
    judge.add_argument(
        "--extra-header",
        action="append",
        default=[],
        metavar="'NAME: VALUE'",
        help="Optional provider-specific header; may be supplied more than once",
    )
    judge.add_argument(
        "--no-json-mode",
        action="store_true",
        help="Omit response_format for providers that do not support JSON mode",
    )
    summary = subparsers.add_parser("summarize", help="calculate win rates and diagnostics")
    summary.add_argument("--comparisons", required=True)
    summary.add_argument("--judgments", required=True)
    summary.add_argument("--output", required=True)
    summary.add_argument("--seed", type=int, default=42)
    summary.add_argument("--bootstrap-samples", type=int, default=10000)
    summary.add_argument("--length-match-relative", type=float, default=0.20)
    args = parser.parse_args()
    if args.command == "prepare":
        write_jsonl(args.output, make_comparisons(args.responses_a, args.responses_b, args.model_a, args.model_b, args.seed))
    elif args.command == "judge":
        api_key = os.getenv(args.api_key_env) if args.api_key_env else None
        if args.api_key_env and not api_key:
            raise SystemExit(f"Set {args.api_key_env} before calling the judge command.")
        try:
            extra_headers = parse_extra_headers(args.extra_header)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        write_jsonl(
            args.output,
            run_judge(
                read_jsonl(args.comparisons),
                args.judge_model,
                args.judge_endpoint,
                api_key,
                args.api_key_header,
                args.api_key_prefix,
                not args.no_json_mode,
                extra_headers,
            ),
        )
    else:
        result = summarize(read_jsonl(args.comparisons), read_jsonl(args.judgments), args.seed, args.bootstrap_samples, args.length_match_relative)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
