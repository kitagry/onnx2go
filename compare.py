import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort

from reference import encode, infer, make_session, make_tokenizer


def summarize(samples):
    ordered = sorted(samples)
    return {"p50": ordered[math.ceil(len(samples)*.5)-1],
            "p95": ordered[math.ceil(len(samples)*.95)-1], "samples": samples}


def check(ref, got):
    for key, value in ref.items():
        a, b = np.asarray(value), np.asarray(got[key])
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"invalid {key}")
        equal = np.array_equal(a, b) if key == "Order" else np.allclose(b, a, atol=1e-5, rtol=1e-4)
        if not equal:
            raise ValueError(f"{key} mismatch")


def finish(values):
    if values.ndim == 1:
        scores = 1 / (1 + np.exp(-values.astype(np.float64)))
        return dict(Logits=values, Scores=scores, Order=np.argsort(-values, kind="stable"))
    scores = np.sum(values[1:] * values[0], axis=1)
    return dict(Embeddings=values, Scores=scores, Order=np.argsort(-scores, kind="stable"))


def read_sample(proc):
    line = proc.stdout.readline()
    try:
        return json.loads(line)
    except json.JSONDecodeError as exc:
        rest, _ = proc.communicate()
        report = (line + rest).strip()
        raise RuntimeError(report or f"Go comparison exited with status {proc.returncode}") from exc


def measure(proc, prefix, request, threads, rounds):
    tokenizer = make_tokenizer(prefix)
    session = make_session(prefix, threads)
    feed = encode(tokenizer, request, prefix)
    print(json.dumps(request), file=proc.stdin, flush=True)
    ids, mask = read_sample(proc)
    if ids != feed["input_ids"].ravel().tolist() or mask != feed["attention_mask"].ravel().tolist():
        raise ValueError("tokenization mismatch")
    if prefix and np.any(feed["token_type_ids"]):
        raise ValueError("expected zero token types")

    def run_go():
        print("run", file=proc.stdin, flush=True)
        return read_sample(proc)

    def run_ort():
        start = perf_counter_ns()
        values = infer(session, feed)
        core = perf_counter_ns() - start
        start = perf_counter_ns()
        result = finish(infer(session, encode(tokenizer, request, prefix)))
        full = perf_counter_ns() - start
        return core, full, finish(values), result

    times = {"go": [[], []], "ort": [[], []]}
    runners = [("go", run_go), ("ort", run_ort)]
    for i in range(rounds + 1):
        pair = {key: run() for key, run in runners}
        runners.reverse()
        for key, sample in pair.items():
            for j in range(2):
                check(pair["ort"][2], sample[j+2])
                if i:
                    times[key][j].append(sample[j]/1e6)
    return {key: dict(core_ms=summarize(core), full_ms=summarize(full))
            for key, (core, full) in times.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["rank", "e5", "minilm"])
    parser.add_argument("--rounds", type=int, default=10)
    args = parser.parse_args()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    threads = len(os.sched_getaffinity(0))
    if threads > 4 or args.rounds < 1:
        parser.error("select 1-4 CPUs with taskset and at least one round")
    request = json.load(sys.stdin)
    if (not isinstance(request["Query"], str) or not isinstance(request["Docs"], list)
            or not all(isinstance(doc, str) for doc in request["Docs"])
            or not 1 <= len(request["Docs"]) <= 10):
        parser.error("expected 1-10 documents")
    prefix = "" if args.model == "rank" else args.model.upper()+"_"
    weights = "model" if not prefix else args.model
    root = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)/"generated"
        model = Path(os.environ[prefix+"MODEL"]).resolve()
        subprocess.run(["go", "run", "-buildvcs=false", "./cmd/onnx2go", "generate", model,
                        "--output", dest, "--package", "model"], cwd=root, check=True, stdout=sys.stderr)
        shutil.copy(root/"compare_test.go", dest)
        subprocess.run(["go", "test", "-buildvcs=false", "-c", "-tags", "comparison",
                        "-o", "compare.test", "."], cwd=dest, check=True)
        env = dict(os.environ, GOMAXPROCS=str(threads), COMPARE_WEIGHTS=f"out/{weights}.bin",
                   COMPARE_TOKENIZER=str(Path(os.environ[prefix+"TOKENIZER"]).resolve()))
        with subprocess.Popen(["./compare.test"], cwd=dest, env=env, text=True,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            result = measure(proc, prefix, request, threads, args.rounds)
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Go comparison failed")
    arch = subprocess.check_output(["go", "env", "GOAMD64"], text=True).strip()
    print(json.dumps(dict(model=args.model, threads=threads, arch=arch,
                          ort_version=ort.__version__, **result)))


if __name__ == "__main__":
    main()
