"""Create or grade the five-position poster prompts with a local vLLM judge."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from .inputs import add_input_args, load_inputs, output_path, positive_int
from evaluation.jsonl import read_jsonl
from evaluation.poster import DIMENSIONS, METHODS, RUBRIC, SLOTS

RATING = {
    "type": "object", "additionalProperties": False,
    "properties": {
        **{dim: {"type": "integer", "minimum": 1, "maximum": 5} for dim in DIMENSIONS},
        "feedback": {"type": "string"},
    },
    "required": [*DIMENSIONS, "feedback"],
}
SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {slot: RATING for slot in SLOTS},
    "required": list(SLOTS),
}


def prepare(posts, by_method, shards):
    """Recreate the original forward order and random five-position rotation."""
    rng = random.Random(42)
    rotation = random.Random(16242)
    rubric = RUBRIC.read_text(encoding="utf-8").strip()
    for index, post in enumerate(posts):
        offset = index % len(METHODS)
        if offset == 0:
            block = rng.sample(METHODS, len(METHODS))
        forward = block[offset:] + block[:offset]
        cycle = rotation.sample(range(len(METHODS)), len(METHODS))
        positions = [cycle.index(i) for i in range(len(METHODS))]
        pid = post["post_id"]
        for step in range(len(METHODS)):
            displayed = [forward[cycle[(pos + step) % len(METHODS)]] for pos in positions]
            context = dict(subreddit=post["subreddit"], post=post["post"],
                           replies={slot: by_method[m][pid] for slot, m in zip(SLOTS, displayed, strict=True)})
            prompt = rubric + "\n\n" + json.dumps(context, ensure_ascii=False, indent=2).replace("<", r"\u003c")
            yield dict(post_id=pid, order="forward" if step == 0 else f"position_{step}", displayed=displayed,
                       prompt=prompt, sha256=sha256(prompt.encode()).hexdigest(), shard=index % shards)


def validate_rating(value):
    if not isinstance(value, dict):
        raise ValueError("Expected a rating object")
    feedback = value.get("feedback")
    if (not isinstance(feedback, str) or not feedback.strip()
            or any(type(value.get(dim)) is not int or not 1 <= value[dim] <= 5 for dim in DIMENSIONS)):
        raise ValueError("An incomplete reply rating was returned")


def validate_result(result):
    if not isinstance(result, dict) or result.keys() != set(SLOTS):
        raise ValueError("Expected five anonymous reply ratings")
    for value in result.values():
        validate_rating(value)
    return result


def repeating_tail(text):
    tail = text[-4096:]
    for width in range(1, 65):
        repeats = max(12, 256 // width)
        if len(tail) >= width * repeats and tail[-width:] * repeats == tail[-width * repeats:]:
            return True
    if len(tail) == 4096:
        previous = tail.rfind(tail[-64:], 0, len(tail) - 64)
        width = len(tail) - 64 - previous
        return previous >= 0 and 64 <= width <= 1024 and tail[-width:] * 6 == tail[-6 * width:]
    return False


def read_stream(response, thinking):
    """Use the first complete, schema-valid score object from a streamed response."""
    parts = []
    thinking_chars = 0
    recent_thought = ""
    recent_text = ""
    events = 0
    for line in response:
        if not line.startswith(b"data: "):
            continue
        body = line[6:].strip()
        if body == b"[DONE]":
            break
        chunk = json.loads(body)
        if "error" in chunk:
            raise ValueError(str(chunk["error"])[:200])
        if not chunk.get("choices"):
            continue
        choice = chunk["choices"][0]
        delta = choice["delta"]
        thought = delta.get("reasoning") or delta.get("reasoning_content") or ""
        thinking_chars += len(thought)
        recent_thought = (recent_thought + thought)[-4096:]
        text = delta.get("content") or ""
        if text:
            recent_text = (recent_text + text)[-4096:]
            parts.append(text)
            if text.rstrip().endswith("}"):
                try:
                    scores = validate_result(json.loads("".join(parts)))
                except (ValueError, AttributeError):
                    continue
                if thinking and not thinking_chars:
                    raise ValueError("Expected reasoning from this judge")
                return scores, {"thinking_chars": thinking_chars}
        events += 1
        if events % 32 == 0 and repeating_tail(recent_thought if thought else recent_text):
            raise ValueError("Judge repeated the same passage")
        if choice.get("finish_reason"):
            break
    raise ValueError("Stream ended before a complete score")


def request_score(task, name, port, profile, schema=SCHEMA, validator=validate_result, schema_name=None):
    temperatures = (0, .35, .65, .85) if profile["stream"] else (0, 0, 0)
    for attempt, temp in enumerate(temperatures):
        payload = {
            "model": name, "messages": [{"role": "user", "content": task["prompt"]}],
            "seed": 42 + attempt if profile["stream"] else 42, "temperature": temp,
            "response_format": {"type": "json_schema", "json_schema": {
                "name": schema_name or ("scores" if profile["stream"] else "reddit_reply_scores"),
                "strict": True, "schema": schema,
            }},
        }
        if profile["thinking"]:
            payload["chat_template_kwargs"] = {"enable_thinking": True}
        if profile["budget"] is not None:
            payload.update(max_tokens=profile["budget"] + 1024, thinking_token_budget=profile["budget"])
        if profile["stream"]:
            payload["stream"] = True
        req = Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                      data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        try:
            with build_opener(ProxyHandler({})).open(req, timeout=900) as response:
                if profile["stream"]:
                    result, extra = read_stream(response, profile["thinking"])
                else:
                    reply = json.load(response)
                    choice = reply["choices"][0]
                    if choice["finish_reason"] != "stop":
                        raise ValueError("Judge did not complete the rating")
                    extra = {"usage": reply["usage"]}
                    if profile["thinking"] and not (reply["usage"].get("completion_tokens_details") or {}).get(
                            "reasoning_tokens", 0):
                        raise ValueError("Expected reasoning tokens from this judge")
                    result = validator(json.loads(choice["message"]["content"]))
            return {
                **{k: task[k] for k in ("post_id", "order", "displayed", "sha256")},
                "judge": name, "result": result, "temperature": temp, **extra,
            }
        except HTTPError as exc:
            if exc.code < 500 or attempt == len(temperatures) - 1:
                raise
        except (OSError, ValueError, KeyError, AttributeError):
            if attempt == len(temperatures) - 1:
                raise
        time.sleep(2**attempt)


def score(args, name, profile, *, schema=SCHEMA, validator=validate_result, schema_name=None):
    tasks = [j for j in read_jsonl(args.tasks) if args.shard is None or j["shard"] == args.shard]
    index = {}
    for j in tasks:
        key = j["post_id"], j["order"]
        if key in index or sha256(j["prompt"].encode()).hexdigest() != j["sha256"]:
            raise ValueError(f"Duplicate task or mismatched prompt hash for {key}")
        index[key] = j
    if not index:
        raise ValueError("No matching tasks")
    target = output_path(args.output)
    done = set()
    if target.exists():
        for row in read_jsonl(target):
            key = row["post_id"], row["order"]
            if (key in done or key not in index or row.get("judge") != name
                    or any(row[k] != index[key][k] for k in ("sha256", "displayed"))):
                raise ValueError(f"Existing output does not match this judge and task {key}")
            validator(row["result"])
            done.add(key)
    pending = [task for key, task in index.items() if key not in done]
    failed = 0
    with target.open("a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(request_score, j, name, args.port, profile, schema, validator, schema_name): j
            for j in pending
        }
        for future in as_completed(futures):
            try:
                row = future.result()
            except (OSError, ValueError, KeyError, AttributeError) as exc:
                job = futures[future]
                print(f'{job["post_id"]}/{job["order"]}: {exc}', file=sys.stderr)
                failed += 1
                continue
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    if failed:
        raise SystemExit(f"{failed} incomplete tasks. Rerun this command to resume.")
    print(f"{len(tasks)} judgments in {target}")


def judge_main(name, port, flags, *, thinking=False, budget=None, stream=False, context="auto", sequences=48):
    parser = argparse.ArgumentParser(description=f"Serve and score poster prompts with {name}.")
    commands = parser.add_subparsers(dest="command", required=True)
    serving = commands.add_parser("serve", help="start a local vLLM process on the visible GPU")
    serving.add_argument("--weights", type=Path, required=True)
    serving.add_argument("--port", type=int, default=port)
    serving.add_argument("--gpu-memory-utilization", type=float, default=.87)
    scoring = commands.add_parser("score", help="grade an existing task JSONL")
    scoring.add_argument("--tasks", type=Path, required=True)
    scoring.add_argument("--output", type=Path, required=True)
    scoring.add_argument("--shard", type=int)
    scoring.add_argument("--workers", type=positive_int, default=40)
    scoring.add_argument("--port", type=int, default=port)
    args = parser.parse_args()
    if args.command == "score":
        score(args, name, {"thinking": thinking, "budget": budget, "stream": stream})
        return
    if not args.weights.is_dir():
        parser.error(f"Model directory does not exist: {args.weights}")
    command = ["vllm", "serve", str(args.weights.resolve()), "--served-model-name", name,
               "--host", "127.0.0.1", "--port", str(args.port), "--language-model-only",
               "--max-model-len", str(context), "--max-num-seqs", str(sequences),
               "--max-num-batched-tokens", "8192", "--seed", "42", "--disable-log-requests",
               "--gpu-memory-utilization", str(args.gpu_memory_utilization), *flags]
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_args(parser)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shards", type=positive_int, default=4)
    args = parser.parse_args()
    posts, replies = load_inputs(args.posts, args.reply)
    with output_path(args.output).open("x", encoding="utf-8") as f:
        for task in prepare(posts, replies, args.shards):
            f.write(json.dumps(task, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
