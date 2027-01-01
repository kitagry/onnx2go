# Ruri Japanese retrieval

Use Python 3.12 with `compat/requirements.txt` and `sentencepiece==0.2.3`. Download the pinned [FP32 model](https://huggingface.co/onnx-community/ruri-v3-310m-ONNX/resolve/fcf9f60dcb54b4271358de97c0688ec2b97325a6/onnx/model.onnx), [tokenizer.json](https://huggingface.co/cl-nagoya/ruri-v3-310m/resolve/18b60fb8c2b9df296fb4212bb7d23ef94e579cd3/tokenizer.json) and [tokenizer.model](https://huggingface.co/cl-nagoya/ruri-v3-310m/resolve/18b60fb8c2b9df296fb4212bb7d23ef94e579cd3/tokenizer.model) into a directory outside the repository. Set `RURI` to its absolute path.

Run from the repository root.

```sh
root=$PWD
work=$(mktemp -d)
go build -o "$work/onnx2go" ./cmd/onnx2go
cd "$work"
go mod init example.org/client
./onnx2go generate "$RURI/model.onnx" --output net --aot
cp "$root/compat/ruri.go.txt" main.go
CGO_ENABLED=0 go build -o worker .
python "$root/compat/ruri.py" "$RURI"
```

The driver checks token IDs and masks against SentencePiece and compares every hidden component, including padding, against optimized ONNX Runtime CPU. The 4×20 case ranks documents by cosine similarity of masked means. The expected order is Fuji, Kita, cherry blossoms. Each printed duration is one sample without initialization.

On a single validation run with Go 1.27.3 (CGO disabled, default amd64, no SIMD experiment) and ONNX Runtime 1.32.0 CPU with one intra-op thread, all 72,960 components matched exactly. The 4×20 scores were 0.938516, 0.914181 and 0.768270 in rank order. Before optimization the 4×20 inference took about 29 s in Go and 0.28 s in ORT. These single samples do not estimate throughput or percentiles.
