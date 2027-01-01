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
