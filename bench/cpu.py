import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
MODELS = {"rank": ("", "model"), "e5": ("E5_", "e5"), "minilm": ("MINILM_", "minilm")}


def engines(i):
    return ("ort", "go") if i % 2 else ("go", "ort")


def summarize(row):
    ms = sorted(row["ms"])
    seconds = row["seconds"]
    if not ms or not all(0 < x < math.inf for x in [seconds, *ms]):
        raise ValueError("invalid timing")
    n = len(ms)
    return (
        ms[(n - 1) // 2],
        ms[math.ceil(0.95 * n) - 1],
        n / seconds,
        100 * sum(x <= 100 for x in ms) / n,
    )


def check(name, go, ort):
    batch, size = (2, 2) if name == "rank" else (3, 3 * 384)
    if (
        go["n"] <= 0
        or len(go["ids"]) != batch * go["n"]
        or len(go["mask"]) != len(go["ids"])
        or len(go["values"]) != size
        or len(go["scores"]) != 2
        or sorted(go["order"]) != [0, 1]
    ):
        raise ValueError("invalid input or output shape")
    for key in ("ids", "mask", "n", "order"):
        if go[key] != ort[key]:
            raise ValueError(key)
    for key in ("values", "scores"):
        for a, b in zip(go[key], ort[key], strict=True):
            if not math.isfinite(b) or not abs(a - b) <= 1e-5 + 1e-4 * abs(b):
                raise ValueError((key, a, b))


def init_module(work):
    (work / "go.mod").write_text(
        "module example.org/bench\n\ngo 1.27.0\n\nrequire github.com/yalue/onnxruntime_go v1.38.1\n"
    )


def run(name, work, cpus):
    prefix, weights = MODELS[name]
    graph = os.environ[prefix + "MODEL"]
    folder = work / name
    start = time.monotonic()
    subprocess.run(
        [work / "gen", "generate", graph, "--output", folder, "--package", "model"], cwd=work, check=True
    )
    generation = time.monotonic() - start
    source = (ROOT / "worker.go.in").read_text()
    pool = (
        "return data"
        if name == "rank"
        else """
    spans := make([]int, batch)
    for i := range spans { spans[i] = n }
    return must(unit(meanPool(data, spans, mask, n)))"""
    )
    (folder / "worker_test.go").write_text(source.replace("POOL_OUTPUT", pool))
    subprocess.run(["go", "test", "-buildvcs=false", "-c", "-o", "worker", "."], cwd=folder, check=True)
    for clients in (1, 8):
        for mode in ("core", "full"):
            rows = {"go": [], "ort": []}
            for i in range(4):
                pair = {}
                for engine in engines(i):
                    env = dict(
                        os.environ,
                        GOMAXPROCS=str(clients),
                        ENGINE=engine,
                        MODE=mode,
                        GRAPH=graph,
                        WEIGHTS=f"out/{weights}.bin",
                        TOK=os.environ[prefix + "TOKENIZER"],
                        KIND=name,
                    )
                    affinity = ",".join(map(str, cpus[:clients]))
                    raw = subprocess.check_output(
                        ["taskset", "-c", affinity, "./worker"], cwd=folder, env=env
                    )
                    pair[engine] = json.loads(raw)
                check(name, pair["go"], pair["ort"])
                for engine, row in pair.items():
                    rows[engine].append((*summarize(row), row["rss"], row["init_ms"]))
            length = pair["go"]["n"]
            for engine, runs in rows.items():
                print(
                    json.dumps(
                        dict(
                            model=name,
                            batch=len(pair["go"]["ids"]) // length,
                            length=length,
                            clients=clients,
                            mode=mode,
                            engine=engine,
                            generation_s=generation,
                            runs=runs,
                            medians=list(map(median, zip(*runs))),
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) != 8:
        sys.exit("select eight logical CPUs with taskset")
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["GOWORK"] = "off"
        work = Path(tmp)
        init_module(work)
        subprocess.run(["go", "mod", "download", "github.com/yalue/onnxruntime_go"], cwd=work, check=True)
        subprocess.run(["go", "build", "-o", work / "gen", "./cmd/onnx2go"], cwd=ROOT.parent, check=True)
        for name in sys.argv[1:] or MODELS:
            run(name, work, cpus)
