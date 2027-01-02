# onnx2go

Compile an ONNX graph into a Go 1.27 package and a separate weight file. Generation and inference use Go only. Supply a new output directory for each model. The compiler reads the whole model into memory. Only use trusted models with inline tensor data.

```sh
go test ./...
go build -o onnx2go ./cmd/onnx2go
./onnx2go generate model.onnx --output ./model
```

## Import from an application

Inside a Go module, generation uses the nearest parent `go.mod`. For example, in module `example.org/app`, run one of these commands with a new destination.

```sh
onnx2go generate model.onnx --output ./internal/search
onnx2go generate model.onnx --output ./internal/my-model --package mymodel
```

Import `example.org/app/internal/search` as `search` or `example.org/app/internal/my-model` as `mymodel`. The last directory name sets the package name unless overridden. Use `--package` for invalid identifiers, Go keywords, `_`, `documentation` or `main`. The directory must still form a valid Go import path outside vendored dependencies. Outside a module, default generation creates a standalone module named `model` except for BGE, ModernBERT and Japanese static embeddings, which require an existing module.

Each package exposes `Input`, `Output` and `Run(ctx, input)` on the loaded model. Field names capitalize words separated by punctuation or underscores. Names without an exported first letter get a `Value` prefix. Collisions get numeric suffixes starting at 2 in graph order.

## INT8 weights

Generation folds constant `DequantizeLinear` nodes with signed INT8 data, a positive scalar FP32 scale and an optional matching INT8 zero point. Opset 13+ also accepts per-axis scales. The resulting graph must match a supported FP32 pattern. Generated weights and inference stay FP32. Dynamic quantization and integer matrix multiplication are unsupported.

Quantization can change rankings. Compare against the same graph with ONNX Runtime optimizations disabled to isolate conversion errors. Optimized ONNX Runtime can fuse projections into `MatMulNBits` and exceed the tolerance below.

## Direct node calls

Use `onnx2go generate model.onnx --output ./net --aot` for graphs in dependency order with a single default-domain opset (11, 14, 17 or 18). The generated package calls each operator directly and includes only the operators used. Choose either `--aot` or `--bert`.

Use `net.Tensor` (FP32), `net.IntTensor` (INT64) or `net.BoolTensor` with `Shape []int` and row-major `Data`. Named dimensions must match. Empty dimensions are unsupported. Temporary tensors are limited to 2^30 elements or the platform allocation bound, whichever is smaller.

The supported subset includes arithmetic and comparisons with broadcasting, MatMul (rank ≥2), Relu, Erf, Sin, Cos, Sqrt, last-axis Softmax and LayerNormalization, Shape, Gather (axis 0 or 1), Range (unit step), Cast, Where, Constant, ConstantOfShape, Concat, Split, Transpose, Squeeze, Unsqueeze, Expand, Reshape and single-axis unit-step Slice. Unsupported dynamic shapes fail at runtime. Erf and Softmax adapt [ONNX Runtime MLAS](https://github.com/microsoft/onnxruntime/tree/main/onnxruntime/core/mlas/lib) and include its [MIT license](internal/compiler/_runtime/LICENSE-onnxruntime).

With default opset 14, an additional `com.microsoft` opset 1 import is supported only for `com.microsoft::FastGelu` with one FP32 input, one output and no attributes. Graphs using this operator may also import `ai.onnx.ml` version 5 and version 1 of `ai.onnx.training`, `ai.onnx.preview.training`, `com.microsoft.experimental`, `com.microsoft.nchwc` and `org.pytorch.aten`. Duplicate imports and nodes from these six domains are rejected.

For ONNX Runtime compatibility, default-domain opset 14 also accepts the nonstandard `SimplifiedLayerNormalization` operator. It requires a nonscalar FP32 input, an FP32 scale vector matching the last dimension, one output, explicit `axis=-1`, `stash_type=1` and a finite positive `epsilon`. It does not subtract the mean.

Flatten supports FP32 inputs with axis 1. BatchNormalization supports inference on FP32 matrices with one vector per parameter, positive epsilon and a single output.

Reshape with `allowzero=1` requires a constant shape vector with positive dimensions.

Gemm supports FP32 inputs of shapes `[M,K]`, `[N,K]`, and `[N]` with `transA=0`, `transB=1`, and `alpha=beta=1`.

Opset 14 supports scalar BOOL Constant nodes with a tensor-valued `value` attribute.

Opset 14 supports NonZero on BOOL matrices with at least one true element and GatherND on INT64 matrices with INT64 index pairs of shape `[N,2]` and `batch_dims=0`.

Opset 14 supports inclusive forward CumSum on nonempty INT64 vectors with a scalar INT64 axis of 0 or -1. A private scalar INT32 Constant used only as a CumSum axis is also accepted. Run rejects intermediate overflow. A single-element vector can produce an empty internal prefix in a private `Slice(x, [0], [-1], [0], [1]) → CumSum(axis=0) → Concat([0], sums, axis=0)` chain with constant parameters.

Opset 14 accepts a restricted Loop with a positive trip count, a constant true condition and one scan output. Each iteration slices an INT64 ID vector, gathers FP32 matrix rows and averages them along axis zero. An empty interval within the vector produces a zero row. Loop-carried values are unsupported. The ID vector must be nonempty except for a private single-use `NonZero → Transpose(perm=[1,0]) → GatherND` chain whose result feeds only the Loop and one Shape node. In that case an empty vector requires every interval to start and end at zero.

Opsets 14, 17 and 18 support INT64 ReduceSum with an explicit one-element last-axis vector and `noop_with_empty_axes=0` (the default). Run rejects any intermediate sum outside the INT64 range in input order.

Pow supports two FP32 inputs with broadcasting. ReduceMean supports FP32 data with a single last axis or omitted axes. Opset 14 also accepts FP32 matrices with explicit `axes=[0]` and `keepdims=0`, summing rows in input order in FP32. Omitted axes reduce all dimensions unless opset 18 sets `noop_with_empty_axes=1`. Opset 11 Softmax defaults to axis 1 and requires the last axis. Opset 11 excludes Split and LessOrEqual. LayerNormalization requires opset 17 or 18.

MatMul sums FP32 products in blocks of 256. Cancellation can lose small terms. For example, the dot product of 255 zeros followed by `[1e10, -1e10, 1]` with 258 ones returned 0 in both Go and ONNX Runtime 1.32.0 on the tested amd64 CPU. The exact sum is 1. Other kernels can round differently.

On amd64 CPUs supporting the v4 baseline, build the generated package with `CGO_ENABLED=0 GOEXPERIMENT=simd GOAMD64=v4` to accelerate MatMul with eligible constant right operands. On arm64, `CGO_ENABLED=0 GOEXPERIMENT=simd` selects NEON kernels for MatMul, Erf and fused elementwise operations. The MatMul kernels round each multiply-add once, as ONNX Runtime does, so a result can differ from the scalar path in the last bit. Other builds retain the scalar path for constant right operands.

## Matrix graphs

For default-domain opsets 11–18, the generated package supports FP32 matrices, MatMul, Add, Mul, Relu, initializers and tensor-valued Constant nodes. Add and Mul accept equal shapes or a matching row bias (vector or one row). Outputs and ordinary matrix inputs have rank two. Dimensions must be positive integers or named symbols. Shared symbols must match across inputs. MatMul requires matching inner dimensions at compile time. Other broadcasts, anonymous dimensions, unused nodes, sparse tensors and external data are unsupported.

A single rank-four FP32 input can feed a leading Flatten (axis 1) or a constant Reshape to the same batch size and flattened width. Use `Image{Shape: []int{batch, channels, height, width}, Data: pixels}` with row-major data. Only Flatten allows a dynamic batch. Other dimensions must be fixed. Matrix BatchNormalization supports inference with constant channel vectors.

The compiler folds constants, fuses single-use operations with Relu and reuses buffers after the last consumer. For a graph with input `x` and output `z`, use row-major data. A matching FP32 initializer supplies the default for a pointer input. An optional FP32 matrix consumed by `OptionalGetElement` (opset 15+) is also a pointer. Unwrapping nil returns an error.

```go
import (
    "context"
    "example.org/app/internal/search"
)

func infer(ctx context.Context) (search.Tensor, error) {
    m, err := search.Load("internal/search/weights.bin")
    if err != nil {
        return search.Tensor{}, err
    }
    out, err := m.Run(ctx, search.Input{
        X: search.Tensor{Rows: 1, Cols: 2, Data: []float32{1, 2}},
    })
    return out.Z, err
}
```

## Encoders

For fine-tuned models matching the [opset 14 BERT pattern](compat/bert.md), use `onnx2go generate model.onnx --bert --output ./encoder`. Supply token IDs, masks and segment IDs to the generated `Run` to get the last hidden state at each position. This mode needs no tokenizer dependency and leaves module files untouched.

The default encoder patterns generate SIMD packages. The compiler matches data flow, attributes, parameter shapes and shape-building expressions. Except for BGE and ModernBERT, it accepts reordered nodes and changed finite FP32 parameters. BGE and ModernBERT require the exact ONNX and tokenizer checksums in [models.json](compat/models.json). The compiler requires the original input signatures, dynamic batch and sequence dimensions, layer structures, widths and tokenizer files. The rotary classifier uses opset 14 with Microsoft FastGelu 1. E5 and BGE use opset 11 and multilingual MiniLM and ModernBERT use opset 14. Their internal operators are only supported within these patterns.

Use `Tensor[int64]{Shape: []int{batch, length}, Data: ids}` for `InputIds`, `AttentionMask` and, for search encoders, `TokenTypeIds` (0 or 1). Supply every field. `Run` returns row-major `Tensor[float32]` values with the graph output shape. The classifier returns `Logits` of shape [batch, 1]. Search encoders return `LastHiddenState` of shape [batch, length, 384], including padding positions.

### Migration

- Replace matrix `Run(inputs)` with `RunMap(inputs)` for the string-keyed API.
- Use `RunTokens` for the previous encoder scratch-buffer API. The standalone `model/ranker` package retains its original `Run`. The root classifier package also exposes `Open` and `Rerank`.
- Build `./cmd/rerank` or `./cmd/search` instead of `.`. Flags and JSON are unchanged. Regenerate after moving a package to a different module path.

## Inputs

Supply the original files from the indicated revision and export the corresponding path variables. Each model can be generated alone.

| Model | Revision | `onnx/model.onnx` | `tokenizer.json` |
|---|---|---|---|
| hotchpotch/japanese-reranker-xsmall-v2 | `de99fd2f16c7b5df1df1bcc1d9ad2c16d88ce93a` | `MODEL` | `TOKENIZER` |
| intfloat/multilingual-e5-small | `614241f622f53c4eeff9890bdc4f31cfecc418b3` | `E5_MODEL` | `E5_TOKENIZER` |
| [sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) | `e8f8c211226b894fcb81acc59f3b34ba3efd5f42` | `MINILM_MODEL` | `MINILM_TOKENIZER` |
| [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` | `BGE_MODEL` | `BGE_TOKENIZER` |
| [answerdotai/ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base) | `8949b909ec900327062f0ebf497f51aef5e6f0c8` | `MODERNBERT_ONNX` | `MODERNBERT_TOKENIZER` |
| [hotchpotch/static-embedding-japanese](https://huggingface.co/hotchpotch/static-embedding-japanese) | `95b3d9c80a7ccf604e2b5daee7b1b3eed6b1a9d3` | `STATIC_MODEL` | `STATIC_TOKENIZER` |

Export absolute paths. Regenerate existing encoder packages to include the Linux arm64 NEON kernels. All encoders require Go 1.27's experimental SIMD support at build time. The target selects the kernels at compile time.

```sh
export CGO_ENABLED=0 GOEXPERIMENT=simd
if [ "$(go env GOARCH)" = amd64 ]; then export GOAMD64=v3; fi
```

On amd64, use a v3-capable CPU or set `GOAMD64=v4` on a v4-capable CPU. On Linux arm64, use the commands below directly. To cross-compile a generated command, prefix its `go build` with `GOOS=linux GOARCH=arm64` and run the binary on the target with its weights and tokenizer.

The following examples use a fresh directory outside any module. Save the source path for verification.

```sh
src=$PWD
work=$(mktemp -d)
cp onnx2go "$work/"
cd "$work"
```

## Rerank

```sh
./onnx2go generate "$MODEL" --output ./rank --package model
(cd rank && go build -buildvcs=false -trimpath -o rerank ./cmd/rerank)
echo '{"Query":"first","Docs":["first","second"]}' |
  rank/rerank -tokenizer "$TOKENIZER" -weights rank/out/model.bin
```

The ten-layer reranker truncates pairs to 256 tokens. `Logits` and sigmoid `Scores` follow input order. `Order` contains zero-based document indices sorted by descending logit with stable ties.

### In-process reranking

Generate `rank` as above. In your Go 1.27 module, run the following with the path to that directory.

```sh
go mod edit -require=model@v0.0.0 -replace=model=../rank
```

Import `model/ranker` and call `ranker.Open(weightsPath, tokenizerPath, workers, waiting)` once at startup. Share the returned reranker across requests. It allows up to `workers` active predictions and admits at most `workers + waiting` calls. Excess calls return `ranker.ErrBusy`. Context deadlines cover waiting and inference. Cancellation is cooperative and can take effect after the deadline.

Pass 1–10 candidates to `r.Rerank(ctx, query, []ranker.Candidate{{ID: "a", Text: "rain gear"}})`. Results retain each ID, zero-based input index and sigmoid score in stable descending logit order. Input remains unchanged. The caller decides how to handle errors.

Run the [standalone search handler](examples/search/main.go) with the same build settings and absolute `TOKENIZER` path. It allows four active calls and four waiting calls, uses local sample hits, reranks the first three within a 100 ms budget, preserves the tail and returns the original order on error.

```sh
cp -R "$src/examples" .
(cd examples/search && go test . && go run .)
cp examples/search/testdata/rerank_test.go rank/ranker/
(cd rank && go test -tags integration ./ranker)
```

## Search

### Japanese static embeddings

Use the exact ONNX file and `0_StaticEmbedding/tokenizer.json` from the revision above. Generate in a Go module without a vendor directory. Generation leaves `go.mod` and `go.sum` unchanged. In a fresh module, install the tokenizer as shown. For an existing module, follow the CLI hint if present. A local GoMLX replacement without x/text may require a separate `unicode/norm` install for Unicode normalization.

```sh
mkdir app
(cd app && go mod init example.org/app)
./onnx2go generate "$STATIC_MODEL" --output ./app/embedding
(cd app && GOWORK=off go get github.com/gomlx/go-huggingface/tokenizers/hftokenizer@v0.4.58)
(cd app && GOWORK=off go build -mod=readonly ./embedding)
```

Import `example.org/app/embedding` and run from the app directory with an absolute `STATIC_TOKENIZER` path.

```go
m, err := embedding.Load("embedding/weights.bin")
if err != nil { return err }
tok, err := embedding.TokenizerFrom(os.Getenv("STATIC_TOKENIZER"))
if err != nil { return err }
result, err := m.Search(ctx, tok, embedding.Request{
    Query: "猫の写真",
    Docs: []string{"犬", "写真を撮る猫", "ラーメン"},
})
if err != nil { return err }
fmt.Println(len(result.Embeddings[0]), result.Order)
```

This prints `1024 [1 0 2]`. Search returns L2-normalized query and document vectors in input order, cosine scores and stable descending document indices. Use 1–10 documents. For raw FP32 means, pass 1–11 texts to `tok.Batch` and call `m.Run(ctx, in)`. `SentenceEmbedding` has shape `[batch, 1024]`. Empty rows stay zero. Tokenization adds no special tokens and does not truncate.

### ModernBERT masked language modeling

Generate into a non-vendored Go module. Generation leaves `go.mod` and `go.sum` unchanged. Review the CLI's setup hint before installing the GoMLX BPE tokenizer in the output module. ModernBERT uses x/text for long Unicode combining sequences. If a local GoMLX replacement omits x/text, install the indicated `unicode/norm` package. The generated package includes the ONNX Runtime MIT license for the MLAS routines.

```sh
mkdir app
(cd app && go mod init example.org/app)
./onnx2go generate "$MODERNBERT_ONNX" --output ./app/modern
(cd app && GOWORK=off go get github.com/gomlx/go-huggingface/tokenizers/hftokenizer@v0.4.58)
(cd app && GOWORK=off go build -mod=readonly ./modern)
```

Import `example.org/app/modern` and pass the pinned tokenizer path as `tokenizerPath`. Run from the app directory.

```go
m, err := modern.Load("modern/out/modern.bin")
if err != nil { return err }
tok, err := modern.TokenizerFrom(tokenizerPath)
if err != nil { return err }
in, err := tok.Tokenize(ctx, []string{"The capital of France is [MASK]."})
if err != nil { return err }
out, err := m.Run(ctx, in)
if err != nil { return err }
fmt.Println(out.Logits.Shape)
```

Use 1–10 UTF-8 strings per batch. The tokenizer adds `[CLS]` and `[SEP]`, right-pads shorter rows and rejects sequences over 8192 tokens including special tokens. `Run` returns FP32 logits of shape `[batch, length, 50368]` for every position including padding. Budget about 197 KiB per position for the output alone.

### BGE English retrieval

BGE uses [GoMLX WordPiece](https://github.com/gomlx/go-huggingface/tree/v0.4.58/tokenizers/hftokenizer) (Apache-2.0) and [x/text](https://pkg.go.dev/golang.org/x/text/unicode/norm) (BSD-3-Clause) for CJK compatibility ideographs. The generated math routines adapt [ONNX Runtime MLAS](https://github.com/microsoft/onnxruntime/tree/main/onnxruntime/core/mlas/lib) and include its [MIT license](internal/compiler/_runtime/LICENSE-onnxruntime).

Use an existing, non-vendored Go 1.27 module. Generation leaves `go.mod` and `go.sum` untouched. The CLI checks requirements in the output module and prints a setup command on stderr for missing or older dependencies. For GoMLX v0.4.58 it also checks the indirect requirements of the tokenizer package. It skips active replacements and warns if installing GoMLX would change an active x/text replacement. Review the command before running it, as `go get` can update other requirements.

```sh
mkdir app
(cd app && go mod init example.org/app)
./onnx2go generate "$BGE_MODEL" --output ./app/bge
(cd app && GOWORK=off go get github.com/gomlx/go-huggingface/tokenizers/hftokenizer@v0.4.58 golang.org/x/text/unicode/norm@v0.38.0)
(cd app && go build -mod=readonly -buildvcs=false -o search ./bge/cmd/search)
echo '{"Query":"capital of France?","Docs":["Cats sleep.","Paris is the capital of France."]}' |
  app/search -tokenizer "$BGE_TOKENIZER" -weights app/bge/out/bge.bin
```

For in-process retrieval, import `example.org/app/bge` and create a pool with `NewPool(model, tokenizer, workers)` after `Load` and `TokenizerFrom`. Call `pool.Predict(ctx, Request{Query: query, Docs: docs})`. The first embedding represents the query. The example returns order `[1, 0]` with scores near `[0.2731, 0.7765]`.

`Tokenizer.Tokenize` adds `Represent this sentence for searching relevant passages: ` to the query only. It returns typed inputs with at most 512 tokens per row, including CLS and SEP, right padding and zero token types. `Run` returns all hidden states. `RunTokens` and the pool L2-normalize the CLS vector for each row.

### Multilingual search

```sh
./onnx2go generate "$E5_MODEL" --output ./search --package model
(cd search && go build -buildvcs=false -trimpath -o search ./cmd/search)
request='{"Query":"rain","Docs":["snow","indoor activities","rain gear"]}'
echo "$request" | search/search -tokenizer "$E5_TOKENIZER" -weights search/out/e5.bin
```

Pass raw strings. The E5 binary adds `query: ` and `passage: `, truncates each sequence to 512 tokens including special tokens, and right-pads with tokenizer ID 1. It uses token type 0 and all twelve layers. After masked mean pooling and L2 normalization, `Embeddings` contains the 384-component query vector followed by the document vectors. `Scores` are unscaled cosine similarities in document order. `Order` sorts document indices by descending score with stable ties. All-zero attention masks are rejected.

For multilingual MiniLM, use the same request and response format. MiniLM takes unprefixed text and truncates to 128 tokens including special tokens. In the generated package, `Model.Mean` returns the raw masked mean vectors in row-major order. `Model.RunTokens` and the CLI apply L2 normalization for cosine search.

```sh
./onnx2go generate "$MINILM_MODEL" --output ./mini --package model
(cd mini && go build -buildvcs=false -trimpath -o search ./cmd/search)
echo "$request" | mini/search -tokenizer "$MINILM_TOKENIZER" -weights mini/out/minilm.bin
```

To rerank the top two results with both binaries and jq, use the same request. The second order indexes the shortlist.

```sh
echo "$request" | search/search -tokenizer "$E5_TOKENIZER" -weights search/out/e5.bin |
  jq --argjson q "$request" '{Query:$q.Query, Docs:[.Order[:2][] as $i | $q.Docs[$i]]}' |
  rank/rerank -tokenizer "$TOKENIZER" -weights rank/out/model.bin
```

## Concurrent encoder requests

In the generated package, call `NewPool(model, tokenizer, workers)` once and share the pool across goroutines. Each `pool.Predict(ctx, request)` has exclusive scratch space. The worker count bounds active requests. Each slot retains its largest scratch buffer. Above one maximum-length sequence, pooled scratch capacity rounds up to a multiple of that sequence length. Canceling the context interrupts a wait or stops inference at the next cancellation check.

A single inference splits projection rows and attention heads across up to four goroutines, including the caller. The limit is `GOMAXPROCS` divided by pool slots (at least one), with at least 64 active rows per goroutine for parallel execution. Direct calls with a fresh `Scratch` use the same policy with one slot. Separate pools have independent budgets.

Tune the worker count under concurrent load. More slots reduce queueing but retain more scratch space and can slow each inference. Count successful rankings within the deadline across all requests, including fallbacks in the denominator.

## Verification

Linux arm64 CI runs a synthetic single-layer reranker. To reproduce its benchmark on arm64, run `BENCH_ENCODER=1 go test -count=1 -v -run '^TestGeneratedEncoder$' ./internal/compiler`. It measures a seven-token input with typed `Run` and with `RunTokens` reusing scratch space. Full-model correctness was checked under QEMU. Full-model throughput on arm64 hardware remains unmeasured.

```sh
for dir in rank search mini; do
  cp "$src/pool_test.go" "$src/raw_test.go" "$src/reference.py" "$dir/"
done
cp "$src/main_test.go" "$src/regression_test.go" rank/
cp "$src/e5_test.go" "$src/hidden_test.go" search/
(cd rank && go test -buildvcs=false -tags integration -v .)
(cd search && go test -buildvcs=false -tags integration,e5 -v .)
```

Set `VALIDATION` to a directory containing paired reranker inputs and baseline results (`pairs.json`, `baseline.csv`) for the optional 214-pair regression. For independent comparisons only, install tokenizers 0.21.4, NumPy and onnxruntime 1.32.0 for Python and export `REFERENCE=1`. Run the tests above with each supported CPU target.

To compare MiniLM tokenization, pooled vectors, normalized vectors, scores and order with the Python reference, run the following with the same dependencies. Set `MINILM_REQUEST` to include an additional request.

```sh
cp "$src/minilm_test.go" "$src/hidden_test.go" mini/
(cd mini && go test -buildvcs=false -tags integration,minilm -v .)
```

Set `E5_REQUEST` to a JSON request file to include your own E5 batch. Tests require exact token IDs, masks and E5 ranks. Each logit, normalized component and similarity must be finite and within `1e-5 + 1e-4 * abs(reference)` of the optimized ONNX Runtime reference.

For E5 timings use one logical CPU and one Go scheduler thread. Run the load benchmark in a fresh process for each sample. The steady-state benchmarks reuse scratch space. Encoder timings start from token IDs and include pooling. The other timings include tokenization, similarity and sorting. Neither includes CLI JSON handling.

```sh
export GOMAXPROCS=1
cd search
go test -buildvcs=false -tags integration,e5 -c -o out/search.test .
out/search.test -test.run '^$' -test.bench '^BenchmarkLoad$' -test.benchtime=1x
out/search.test -test.run '^$' -test.bench '^BenchmarkE5$' -test.benchtime=3x -test.count=5
```

## Compare with ONNX Runtime

### CPU comparison from Go

Run from the repository root on Linux with Python 3.10+, a C compiler, the [pinned inputs](#inputs) and the CPU shared library from ONNX Runtime 1.32.0. Set `ORT_LIB` to its absolute path. Select eight logical CPUs on separate cores.

```sh
python3 -m unittest discover -s bench
CGO_ENABLED=1 GOEXPERIMENT=simd GOAMD64=v3 GOWORK=off OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  taskset -c 0-7 python3 bench/cpu.py
```

The script builds a temporary test module with `onnxruntime_go` v1.38.1. Both paths use the same Go tokenizer and FP32 graphs. Core starts at token IDs. Full adds tokenization. Both stop at logits or masked mean, L2-normalized embeddings. ORT includes cgo, tensor wrapping, output copying and Go pooling for search. Go reuses scratch per client. Scores and sorting are outside the timers. Each pair must match IDs, masks and order exactly and pass the [numerical checks](#verification).

One or eight closed-loop clients share one model, with one CPU per client in the affinity set and matching GOMAXPROCS. Each request uses one compute thread. ORT enables all graph optimizations with intra/inter-op threads set to one. Each fresh process checks one result, warms up three times per client and times 104 requests. Four rounds alternate engine order. Each JSON line lists runs and column medians in this order — nearest-rank p50 and p95 (ms), requests/s including output checks, percent within 100 ms, process peak RSS (MiB) and initialization (ms including tokenizer). Generation is timed separately in seconds.

Linux amd64, Go 1.27.3 v3 SIMD, compiler commit `8fddd51`. One synthetic Japanese query and two short documents, repeated with no external queue. Each cell shows **onnx2go / ORT**. All requests finished within 100 ms. Brackets give the range of run p95s.

| Model (batch × padded length) | Clients | Scope | p50 ms | p95 ms [range] | QPS | Peak MiB |
|---|---:|---|---:|---:|---:|---:|
| Reranker (2 × 11) | 1 | core | 5.06 / 4.57 | 5.29 [5.2–7.0] / 4.77 [4.7–4.9] | 196.6 / 218.7 | 174 / 308 |
| Reranker (2 × 11) | 1 | full | 4.91 / 4.72 | 5.18 [5.0–5.4] / 5.05 [4.8–5.5] | 202.0 / 209.9 | 178 / 309 |
| Reranker (2 × 11) | 8 | core | 5.78 / 5.29 | 7.66 [6.9–7.9] / 5.54 [5.5–7.7] | 1297.1 / 1461.7 | 178 / 306.5 |
| Reranker (2 × 11) | 8 | full | 5.84 / 5.58 | 8.25 [7.6–11.7] / 10.14 [7.5–13.2] | 1247.0 / 1253.7 | 177 / 307.5 |
| E5 (3 × 12) | 1 | core | 46.93 / 12.91 | 47.95 [47.8–48.4] / 13.73 [13.3–13.9] | 21.3 / 76.9 | 541 / 938 |
| E5 (3 × 12) | 1 | full | 46.62 / 13.01 | 49.57 [47.3–61.2] / 14.05 [12.9–15.4] | 21.1 / 76.1 | 541 / 938 |
| E5 (3 × 12) | 8 | core | 51.32 / 15.26 | 61.99 [54.7–66.6] / 18.11 [17.5–30.6] | 147.2 / 489.5 | 533 / 929.5 |
| E5 (3 × 12) | 8 | full | 50.28 / 14.60 | 57.20 [54.8–64.8] / 17.55 [16.9–18.4] | 151.0 / 504.8 | 533 / 929 |
| MiniLM (3 × 10) | 1 | core | 36.16 / 11.10 | 38.33 [36.7–47.2] / 11.86 [11.3–12.4] | 27.3 / 89.4 | 534 / 930.5 |
| MiniLM (3 × 10) | 1 | full | 37.09 / 11.85 | 39.80 [38.4–46.1] / 13.47 [12.1–14.4] | 26.7 / 82.6 | 530 / 927 |
| MiniLM (3 × 10) | 8 | core | 42.49 / 13.84 | 51.77 [49.8–53.2] / 24.32 [15.5–27.3] | 177.9 / 501.8 | 519.5 / 916 |
| MiniLM (3 × 10) | 8 | full | 41.11 / 13.68 | 49.82 [45.8–60.5] / 15.41 [14.2–18.1] | 185.2 / 554.2 | 520 / 916 |

ORT delivered about three times the search throughput with eight clients. The reranker had similar full throughput and overlapping p95 ranges. Go used less peak RSS in every case. Peak RSS includes loading and native allocations. These short batches cannot predict queueing or longer inputs.

### Python comparison

On Linux, install the Python verification dependencies above and set the model, tokenizer and SIMD variables as for generation. Choose one to four CPUs with `taskset`. Use the same request and CPU list for repeat runs.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
echo '{"Query":"rain","Docs":["sun","rain gear"]}' |
  taskset -c 0,1 python "$src/compare.py" rank --rounds 10
```

Choose `rank`, `e5` or `minilm`. The script generates Go code in a temporary directory from the same ONNX file used by the CPU session. Both processes inherit CPU affinity. The affinity count sets Go scheduler and ORT intra-op threads. The script checks token IDs, masks, scores, model outputs and order, discards one warm-up and alternates engine order each round.

JSON reports individual samples and nearest-rank p50/p95. `core_ms` starts with token IDs and includes pooling and normalization for search. `full_ms` also includes tokenization, scoring and sorting. Both exclude startup, JSON and IPC. ORT timings include Python bindings and NumPy postprocessing. Only the comparison and reference tests need ORT.

## Limits

Use 1 to 10 documents. Input is tokenized before truncation. The tokenizer supports the pinned vocabularies and normalization tables. Both search encoders use short byte-prefix matches in their precompiled maps. Complex grapheme clusters may differ from the reference tokenizer. These fixed graphs and FP32 kernels do not guarantee exact agreement. One of 214 evaluated pairs exceeded an absolute logit difference of 0.01 against the original model.
