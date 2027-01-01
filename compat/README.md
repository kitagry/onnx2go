# Model compatibility

Use Linux amd64 v3, Go 1.27 and Python 3.12. CI runs only the synthetic tests.

```sh
python -m pip install --only-binary=:all: -r compat/requirements.txt
python -m unittest discover -s compat
```

For a local run, review the licenses and pinned sources in [models.json](models.json).
Use only trusted files. Download into a fresh directory outside the repository.

```sh
models=$(mktemp -d)
jq -r '.[] | [.repo,.revision,.path] | @tsv' compat/models.json |
while read -r repo revision path; do
  curl -fL "https://huggingface.co/$repo/resolve/$revision/$path" \
    -o "$models/$(echo "$repo" | tr / _).onnx"
done
GOEXPERIMENT=simd GOAMD64=v3 python compat/probe.py "$models"
```

Each JSON line reports local availability and SHA-256 (fetch), ONNX decoding
and opsets (parse), CLI generation, an external Go build, typed inference
and comparison with CPU ONNX Runtime. The probe exits nonzero if any model
fails. Later stages are marked `not run`. Each supported signature has one
fixed input, without tokenization. All output shapes must match and each
finite value must be within `1e-5 + 1e-4 * abs(reference)`.

## Results

All ten files passed fetch and parse. A generation failure skips import,
execution and ORT. Passing rows include the maximum absolute error.

| Model | Result |
|---|---|
| BGE small English v1.5 | Generation failed on the embedding table shape |
| Iris classification | Pass, 1.19e-7 |
| ModernBERT base | Generation failed on the two-input encoder opset requirements |
| Fashion MNIST MLP | Pass, 4.77e-6 |
| Japanese reranker xsmall v2 | Pass, 5.96e-7 |
| Static embedding Japanese | Generation failed on INT32 |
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
Fashion MNIST uses Reshape. MNIST uses Flatten and inference BatchNormalization. BGE needs a different vocabulary,
and the Japanese embedding graph also uses Loop.
