"""Two quality probes for a running OpenAI-compatible server, plus a paired comparison.

* gsm8k:     grade-school math, greedy decoding, Qwen3 non-thinking mode. Exercises
             multi-step generation, where weight and activation error accumulate.
* retrieval: a synthetic ~12K-token list of records; the model must return two codes.
             Exercises attention over a long KV cache, where KV error shows up first.

Each case is scored independently and saved with its id, so two runs can be
compared case by case (paired) instead of only by their averages.
"""
import json
import random
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

URL = "http://127.0.0.1:8000/v1/chat/completions"
GSM8K = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"

def gsm8k_cases(n):
    path = Path("data/gsm8k_test.jsonl")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(GSM8K, path)
    rows = [json.loads(line) for line in path.read_text().splitlines()][:n]
    return [{"id": f"gsm8k-{i}",
             "prompt": r["question"] + "\nSolve the problem step by step. "
                       "End with a final line of the form '#### <number>'.",
             "answer": r["answer"].split("####")[-1].strip().replace(",", ""),
             "max_tokens": 512}
            for i, r in enumerate(rows)]

def retrieval_cases(n, records=480, seed=0):
    rng = random.Random(seed)
    cases = []
    for i in range(n):
        units = rng.sample(range(1000, 10000), records)
        codes = [f"{rng.randrange(10**6):06d}" for _ in units]
        lines = [f"Record {k + 1}: the access code for unit-{u} is {c}."
                 for k, (u, c) in enumerate(zip(units, codes))]
        a, b = rng.sample(range(records), 2)            # two targets at random depths
        prompt = ("\n".join(lines) + f"\n\nWhat are the access codes for unit-{units[a]} "
                  f"and unit-{units[b]}? Reply with only the two codes, separated by a comma.")
        cases.append({"id": f"retrieval-{i}", "prompt": prompt,
                      "answer": f"{codes[a]},{codes[b]}", "max_tokens": 32})
    return cases

def is_correct(task, reply, answer):
    if task == "gsm8k":     # the last number written after '####', else the last number
        text = reply.replace(",", "")
        found = (re.findall(r"####\s*\$?\s*(-?\d+(?:\.\d+)?)", text)
                 or re.findall(r"-?\d+(?:\.\d+)?", text))
        return bool(found) and float(found[-1]) == float(answer)
    return re.findall(r"\d{6}", reply)[:2] == answer.split(",")

def score_file(task, path):
    """Re-score saved replies with the current scorer: {case id: correct}."""
    rows = map(json.loads, Path(path).read_text().splitlines())
    return {r["id"]: is_correct(task, r["reply"], r["answer"]) for r in rows}

def ask(case):
    body = {"model": "study", "temperature": 0, "max_tokens": case["max_tokens"],
            "messages": [{"role": "user", "content": case["prompt"]}],
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as resp:
        out = json.load(resp)
    return out["choices"][0]["message"]["content"] or "", out["usage"]["prompt_tokens"]

def run_task(task, cases, out_path, concurrency):
    with ThreadPoolExecutor(concurrency) as pool:
        replies = list(pool.map(ask, cases))
    rows = [{"id": c["id"], "answer": c["answer"], "reply": reply, "prompt_tokens": tokens,
             "correct": is_correct(task, reply, c["answer"])}
            for c, (reply, tokens) in zip(cases, replies)]
    Path(out_path).write_text("".join(json.dumps(r) + "\n" for r in rows))
    return {"accuracy": float(np.mean([r["correct"] for r in rows])), "n": len(rows),
            "mean_prompt_tokens": float(np.mean([r["prompt_tokens"] for r in rows]))}

def paired_delta(task, base_path, cand_path, samples=10_000, seed=0):
    """Candidate minus baseline accuracy in points, with a paired bootstrap 95% interval."""
    base, cand = score_file(task, base_path), score_file(task, cand_path)
    if base.keys() != cand.keys():
        raise ValueError("runs scored different cases")
    diffs = np.array([int(cand[k]) - int(base[k]) for k in sorted(base)])
    rng = np.random.default_rng(seed)
    boots = diffs[rng.integers(0, len(diffs), (samples, len(diffs)))].mean(axis=1)
    low, high = (round(float(v), 1) for v in np.percentile(boots, [2.5, 97.5]) * 100)
    return {"delta_pp": round(float(diffs.mean()) * 100, 1), "ci95_pp": (low, high),
            "gained": int((diffs == 1).sum()), "lost": int((diffs == -1).sum()), "n": len(diffs)}
