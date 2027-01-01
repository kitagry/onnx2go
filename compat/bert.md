# BERT hidden states from token IDs

Use `--bert` for a trusted FP32 ONNX export matching the supported MiniLM
encoder graph. This opt-in path generates a typed Go package with separate
weights. The default generator keeps its model and tokenizer checks.
The ID-only package uses the Go standard library. Generation leaves
`go.mod` and `go.sum` untouched and creates neither file. In a new
application, initialize the module yourself before building.

The supported default-domain opset 14 graph takes dynamic INT64 matrices
`input_ids`, `attention_mask`, `token_type_ids` in that order. It uses
absolute positions (512 rows), two segment embeddings, hidden size 384,
12 heads of size 32 with separate Q/K scaling, a 1536-wide Erf GELU
feed-forward network and post-residual layer normalization (epsilon 1e-12).
The vocabulary size and number of blocks come from the graph. A single
FP32 output contains every position, including padding. The generator
checks the operator pattern and shape expressions. Fused attention,
classification heads, pooling, alternate widths and external weights
are outside this pattern.

## Run in a separate module

Set `MODEL` to an absolute ONNX path. From the repository root with Go 1.27
on Linux amd64 v3:

```sh
work=$(mktemp -d)
go build -buildvcs=false -o "$work/onnx2go" ./cmd/onnx2go
cd "$work"
go mod init example.org/app
./onnx2go generate "$MODEL" --bert --output ./encoder
export CGO_ENABLED=0 GOEXPERIMENT=simd GOAMD64=v3
```

Prepare token IDs externally with the tokenizer and special tokens from
the same checkpoint. Keep IDs in the embedding table's range. Equal
vocabulary sizes cannot establish that token mappings agree. Supply
row-major tensors of identical shape (batch 1–11, length 1–512).
Use masks of 1 for real tokens and 0 for padding, and segment IDs of 0
or 1. No tokenizer, text search or pooling is bundled.

Save as `main.go` and run `go run -mod=readonly -buildvcs=false .` from
the module root. This example assumes at least four vocabulary entries
and the output name `last_hidden_state`. Other output names follow the
standard Go field rules.

```go
package main

import (
	"context"
	"fmt"

	"example.org/app/encoder"
)

func main() {
	m, err := encoder.Load("encoder/out/bert.bin")
	if err != nil {
		panic(err)
	}
	row := func(ids ...int64) encoder.Tensor[int64] {
		return encoder.Tensor[int64]{Shape: []int{1, len(ids)}, Data: ids}
	}
	out, err := m.Run(context.Background(), encoder.Input{
		InputIds:      row(1, 2, 3, 0),
		AttentionMask: row(1, 1, 1, 0),
		TokenTypeIds:  row(0, 0, 1, 0),
	})
	if err != nil {
		panic(err)
	}
	fmt.Println(out.LastHiddenState.Shape)
}
```

## Reproduce the comparison

Use `onnx/model.onnx` from each sentence-transformers revision below.

| Checkpoint | Revision |
| --- | --- |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/onnx) | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| [multi-qa-MiniLM-L6-cos-v1](https://huggingface.co/sentence-transformers/multi-qa-MiniLM-L6-cos-v1/tree/b207367332321f8e44f96e224ef15bc607f4dbf0/onnx) | `b207367332321f8e44f96e224ef15bc607f4dbf0` |

From the repository root, run the following with the two local paths.
The probe tests generation before module initialization, with only
`go.mod`, and with both module files. It builds offline in a separate
module for each checkpoint and checks every output against CPU ONNX
Runtime at absolute tolerance 1e-5 and relative tolerance 1e-4. It runs
the example above and checks rejection of
altered operators, attention axes, transposes, swapped subtraction inputs,
invalid IDs, masks, segment values and a corrupted temporary weight file.

```sh
python -m pip install -r compat/requirements.txt
GOAMD64=v3 GOEXPERIMENT=simd python compat/bert.py all.onnx qa.onnx
```

With Go 1.27.3, amd64 v3 SIMD and CPU ONNX Runtime 1.32.0, all 227,328
values per checkpoint passed across shapes 1×1, 2×7, 1×65 and 1×512.
Maximum absolute errors were 6.08e-6 for all-MiniLM and 7.10e-6 for
multi-qa-MiniLM.
