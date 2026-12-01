import argparse
import json
import random
import re
import socket
import subprocess
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

SEED = 4102026
LENGTHS = (9, 33, 65)
POSITIONS = ("first", "middle", "last")
INSTRUCTION = "Find the matching item in the records. Return only its three-digit code."
ROOT = Path(__file__).resolve().parents[1]


def conditions(count):
    rng = random.Random(SEED)
    for trial in range(count):
        values = rng.sample(range(100, 1000), 130)
        keys, codes = values[:65], values[65:]
        records = [f"Item {key} has code {code}." for key, code in zip(keys, codes)]
        query = f"What is the code for item {keys[0]}?"
        yield trial, 1, "only", "after", keys[0], codes[0], records[0], query
        for length in LENGTHS:
            for position, offset in zip(POSITIONS, (0, length // 2, length - 1)):
                lines = records[1:length]
                lines.insert(offset, records[0])
                for order in ("after", "before") if length == max(LENGTHS) else ("after",):
                    yield trial, length, position, order, keys[0], codes[0], "\n".join(lines), query


def request(base, path, payload=None):
    req = Request(base + path, data=None if payload is None else json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=90) as response:
        return json.load(response)


def code_mentions(output, key):
    return {int(n) for n in re.findall(r"(?<!\d)\d{3}(?!\d)", output) if int(n) != key}


def score(output, key, answer):
    cleaned = output.strip()
    strict = cleaned == str(answer)
    relaxed = code_mentions(cleaned, key) == {answer}
    return strict, relaxed


def make_prompt(records, query, order):
    question = f"Question: {query}"
    record_block = f"Records:\n{records}"
    parts = (record_block, question) if order == "after" else (question, record_block)
    return INSTRUCTION + "\n\n" + "\n\n".join(parts)


def experiment(args):
    base = f"http://127.0.0.1:{args.port}"
    if args.trials < 1 or args.threads < 1:
        raise ValueError("--trials and --threads must be positive")
    if args.output.exists():
        raise FileExistsError(args.output)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", args.port))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    log_path = args.output.with_suffix(".server.log")
    with log_path.open("wb") as log:
        server = subprocess.Popen(
            [str(args.server.resolve()), "-m", str(args.model.resolve()), "-ngl", "0",
             "-c", "2048", "-t", str(args.threads), "-tb", str(args.threads),
             "--host", "127.0.0.1", "--port", str(args.port), "--parallel", "1"],
            stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(f"Inference server exited. See {log_path}")
                try:
                    if request(base, "/health").get("status") == "ok":
                        break
                except URLError:
                    time.sleep(0.4)
            else:
                raise RuntimeError(f"Inference server startup timed out. See {log_path}")
            with args.output.open("x", encoding="utf-8") as handle:
                for trial, length, position, order, key, answer, records, query in conditions(args.trials):
                    prompt = make_prompt(records, query, order)
                    response = request(base, "/v1/chat/completions", {
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0, "max_tokens": 32, "seed": SEED,
                        "cache_prompt": False,
                    })
                    output = response["choices"][0]["message"]["content"]
                    strict, relaxed = score(output, key, answer)
                    row = dict(trial=trial, records=length, position=position, question=order,
                               key=key, answer=answer, prompt=prompt, output=output,
                               strict=strict, relaxed=relaxed,
                               finish_reason=response["choices"][0]["finish_reason"],
                               prompt_tokens=response["usage"]["prompt_tokens"])
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                    if position == "only" and trial % 4 == 0:
                        print(f"Trial {trial + 1}/{args.trials}", flush=True)
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the position-controlled code lookup experiment.")
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--port", type=int, default=18773)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "predictions.jsonl")
    experiment(parser.parse_args())

