# Model compatibility

Use Linux amd64 v3, Go 1.27 and Python 3.12. Pull requests and pushes to main run synthetic compatibility tests.

```sh
python -m pip install --only-binary=:all: -r compat/requirements.txt
python -m unittest discover -s compat
```

## Regression checks

Run **Model regression** manually in Actions or let it run Sundays at 03:17 UTC.
Both triggers share one concurrency group. To run locally, review the licenses
and pins in [models.json](models.json), then run:

```sh
GOEXPERIMENT=simd GOAMD64=v3 python compat/regression.py
```

The runner downloads only the required models to temporary storage.
Pass a directory argument to reuse local files named as below.
Each JSON line identifies the failed stage. Exit 2 indicates a download,
file or checksum failure and takes precedence over a compatibility failure
(exit 1). Only a complete pass exits 0.

To promote a model, verify its license and all stages including CPU ORT
with the full probe. Add its repository and license to `REQUIRED` in
`regression.py`, update `test_required` in `test_regression.py` and rerun
the regression checks. Unlisted models are untested by this workflow.

## Full probe

For a local run, review the licenses and pinned sources in [models.json](models.json).
Use only trusted files. Download into a fresh directory outside the repository.

```sh
models=$(mktemp -d)
jq -r '.[] | [.repo,.revision,.path] | @tsv' compat/models.json |
while read -r repo revision path; do
  curl -fL "https://huggingface.co/$repo/resolve/$revision/$path" \
    -o "$models/$(echo "$repo" | tr / _).onnx"
done
jq -r '.[] | select(.tokenizer_sha256) | [.repo,.revision,(.tokenizer_path // "tokenizer.json")] | @tsv' compat/models.json |
while read -r repo revision path; do
  curl -fL "https://huggingface.co/$repo/resolve/$revision/$path" \
    -o "$models/$(echo "$repo" | tr / _).tokenizer.json"
done
GOEXPERIMENT=simd GOAMD64=v3 python compat/probe.py "$models"
```

Set `BGE_MODEL` to the pinned ONNX path and run `go test ./internal/compiler -run TestBGE` to check model identity, module isolation and repeat generation. Run `go test ./cmd/onnx2go -run TestBGEHints` with the same variable to check CLI hints.

Each JSON line reports local availability and SHA-256 (fetch), ONNX decoding
and opsets (parse), CLI generation, an external Go build, typed inference
and comparison with CPU ONNX Runtime. The probe exits nonzero if any model
fails. Later stages are marked `not run`. BGE, ModernBERT and Japanese static embeddings also require the pinned tokenizers above for local regression.
The probe checks module files before running the documented `go get` in each temporary tokenizer module. The nine BGE batches check WordPiece inputs against Hugging Face, hidden states
against ORT, normalized CLS embeddings, cosine scores and stable rankings.
ModernBERT checks BPE IDs and masks against Hugging Face and every logit against ORT for a padded batch, a 257-token sequence and a long sequence of combining marks. Set `MODERNBERT_ONNX` to the pinned model path and run `go test -p 1 ./internal/compiler ./cmd/onnx2go -run TestModern` to check the graph, checksum and CLI.
Japanese static embeddings check token IDs and masks against Hugging Face, raw vectors against ORT, normalized vectors, cosine scores and stable rankings across nine batches including empty strings, Japanese era symbols, long combining sequences and adjacent unknown tokens. Set `STATIC_MODEL` to the pinned ONNX path and run `go test ./internal/compiler -run Static` to check the graph, checksum and module hints.
Other models use one fixed input without tokenization. All output shapes must match and each
finite value must be within `1e-5 + 1e-4 * abs(reference)`.

## Results

All ten files passed fetch and parse. A generation failure skips import,
execution and ORT. Passing rows include the maximum absolute error.

| Model | Result |
|---|---|
| BGE small English v1.5 | Pass, 0 |
| Iris classification | Pass, 1.19e-7 |
| ModernBERT base | Pass, 0 |
| Fashion MNIST MLP | Pass, 4.77e-6 |
| Japanese reranker xsmall v2 | Pass, 5.96e-7 |
| Static embedding Japanese | Pass, 0 |
| Multilingual E5 small | Pass, 1.16e-6 |
| ResNet18 v1-7 | Generation failed on opset 8 |
| Multilingual MiniLM L12 v2 | Pass, 1.43e-6 |
| MNIST classifier MLP | Pass, 9.54e-7 |

The FP32 matrix path accepts Gemm with unit alpha and beta, no A
transpose and optional transpose of a constant B. The optional bias can
be a constant vector or a single-row matrix. A bias supplied as a graph
input must have shape `[1, N]`. Softmax operates
on matrix rows (axis 1 or -1). Both MNIST probes use a single
`[1, 1, 28, 28]` image with 784 evenly spaced values from 0 to 1.
Fashion MNIST uses Reshape. MNIST uses Flatten and inference BatchNormalization. The Japanese embedding graph also uses Loop.
