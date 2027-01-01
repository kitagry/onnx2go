import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile

import modern
import static_embedding
from probe import HERE, STAGES, build, probe

BGE = "BAAI/bge-small-en-v1.5"
REQUIRED = {
    BGE: "mit",
    static_embedding.REPO: "mit",
    modern.REPO: "apache-2.0",
    "Ritual-Net/iris-classification": "bsd-3-clause",
    "donaldsebleung/fashion-mnist-mlp": "apache-2.0",
    "hotchpotch/japanese-reranker-xsmall-v2": "mit",
    "intfloat/multilingual-e5-small": "mit",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": "apache-2.0",
    "tsilva/mnist-classifier-mlp": "mit",
}


def select(pins):
    selected = [pin for pin in pins if pin["repo"] in REQUIRED]
    if not REQUIRED or sorted(pin["repo"] for pin in selected) != sorted(REQUIRED):
        raise ValueError("missing or duplicate regression model")
    for pin in selected:
        if pin["repo"] in (BGE, modern.REPO, static_embedding.REPO) and not re.fullmatch("[0-9a-f]{64}", pin.get("tokenizer_sha256", "")):
            raise ValueError("missing tokenizer checksum")
        if (pin["license"] != REQUIRED[pin["repo"]]
                or not re.fullmatch("[0-9a-f]{40}", pin["revision"])
                or not re.fullmatch("[0-9a-f]{64}", pin["sha256"])):
            raise ValueError(f"unexpected license or invalid pin for {pin['repo']}")
    return selected


def status(results):
    if any(result["fetch"] != "pass" for result in results):
        return 2
    return int(any(result["ort"] != "pass" for result in results))


def check(cli, pin, directory):
    with tempfile.TemporaryDirectory() as tmp:
        if directory is None:
            path = Path(tmp) / "model.onnx"
            url = "https://huggingface.co/{repo}/resolve/{revision}/{path}".format(**pin)
            args = [
                "curl", "-q", "--silent", "--fail", "--location", "--proto", "=https",
                "--retry", "2", "--max-time", "300", "--output",
            ]
            try:
                subprocess.run([*args, path, url], check=True)
                if "tokenizer_sha256" in pin:
                    tokenizer = "https://huggingface.co/{repo}/resolve/{revision}/".format(**pin)
                    tokenizer += pin.get("tokenizer_path", "tokenizer.json")
                    subprocess.run([*args, path.with_suffix(".tokenizer.json"), tokenizer], check=True)
            except (OSError, subprocess.CalledProcessError) as exc:
                reason = exc.strerror if isinstance(exc, OSError) else f"exit {exc.returncode}"
                return dict(dict.fromkeys(STAGES, "not run"), fetch="fail", reason=f"curl: {reason}")
        else:
            path = directory / (pin["repo"].replace("/", "_") + ".onnx")
        return probe(cli, path, pin)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", nargs="?", type=Path, help="use local files instead of downloading")
    args = parser.parse_args()
    pins = select(json.loads((HERE / "models.json").read_text()))
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        cli = build(Path(tmp))
        for pin in pins:
            result = check(cli, pin, args.directory)
            print(json.dumps({"repo": pin["repo"], **result}), flush=True)
            results.append(result)
    return status(results)


if __name__ == "__main__":
    raise SystemExit(main())
