# onnx2go

Generate packed weights and Go SIMD inference code for two fixed ONNX encoders. Each binary uses pure Go tokenization and inference. It needs only its generated weights and the original tokenizer at runtime.

## Inputs

Supply the original files from the indicated revision and export the corresponding path variables. Either model can be generated alone.

| Model | Revision | `onnx/model.onnx` | `tokenizer.json` |
|---|---|---|---|
| hotchpotch/japanese-reranker-xsmall-v2 | `de99fd2f16c7b5df1df1bcc1d9ad2c16d88ce93a` | `MODEL` | `TOKENIZER` |
| intfloat/multilingual-e5-small | `614241f622f53c4eeff9890bdc4f31cfecc418b3` | `E5_MODEL` | `E5_TOKENIZER` |

Generation uses Python 3.14 with ONNX 1.24.0 and NumPy 2.6.0, plus gofmt. Use Go 1.27 and an amd64 CPU supporting v3 or v4. Run from the repository root.

```sh
export CGO_ENABLED=0 GOEXPERIMENT=simd GOAMD64=v3
```

The generator rejects external tensor data, analyzes graph connections, normalization, attention and projections, then checks the file revision. The intermediate representation drives weight packing, layer binding and kernel generation. The two sets of generated files can coexist. Use `GOAMD64=v4` only on supported CPUs.

## Rerank

```sh
python generate.py "$MODEL"
go test ./...
go build -buildvcs=false -trimpath -o out/rerank .
echo '{"Query":"first","Docs":["first","second"]}' |
  out/rerank -tokenizer "$TOKENIZER" -weights out/model.bin
```

The ten-layer reranker truncates pairs to 256 tokens. `Logits` and sigmoid `Scores` follow input order. `Order` contains zero-based document indices sorted by descending logit with stable ties.

## Search

```sh
python generate.py "$E5_MODEL"
go test -tags e5 ./...
go build -tags e5 -buildvcs=false -trimpath -o out/search .
request='{"Query":"rain","Docs":["snow","indoor activities","rain gear"]}'
echo "$request" | out/search -tokenizer "$E5_TOKENIZER" -weights out/e5.bin
```

Pass raw strings. The E5 binary adds `query: ` and `passage: `, truncates each sequence to 512 tokens including special tokens, and right-pads with tokenizer ID 1. It uses token type 0 and all twelve layers. After masked mean pooling and L2 normalization, `Embeddings` contains the 384-component query vector followed by the document vectors. `Scores` are unscaled cosine similarities in document order. `Order` sorts document indices by descending score with stable ties. All-zero attention masks are rejected.

To rerank the top two results with both binaries and jq, use the same request. The second order indexes the shortlist.

```sh
echo "$request" | out/search -tokenizer "$E5_TOKENIZER" -weights out/e5.bin |
  jq --argjson q "$request" '{Query:$q.Query, Docs:[.Order[:2][] as $i | $q.Docs[$i]]}' |
  out/rerank -tokenizer "$TOKENIZER" -weights out/model.bin
```

## Verification

For independent checks install tokenizers 0.21.4 and onnxruntime 1.32.0 for `python`. With both models generated, run the following for each supported CPU target.

```sh
python -m unittest test_graph
REFERENCE=1 go test -count=1 -v ./...
REFERENCE=1 go test -tags e5 -count=1 -v ./...
```

Set `E5_REQUEST` to a JSON request file to include your own E5 batch. Tests require exact token IDs, masks and E5 ranks. Each logit, normalized component and similarity must be finite and within `1e-5 + 1e-4 * abs(reference)` of the optimized ONNX Runtime reference.

For E5 timings use one logical CPU and one Go scheduler thread. Run the load benchmark in a fresh process for each sample. The steady-state benchmarks reuse scratch space. Encoder timings start from token IDs and include pooling. The other timings include tokenization, similarity and sorting. Neither includes CLI JSON handling.

```sh
export GOMAXPROCS=1
go test -tags e5 -c -o out/search.test .
out/search.test -test.run '^$' -test.bench '^BenchmarkLoad$' -test.benchtime=1x
out/search.test -test.run '^$' -test.bench '^BenchmarkE5$' -test.benchtime=3x -test.count=5
```

## Limits

Use 1 to 10 documents. Input is tokenized before truncation. The tokenizer supports the pinned vocabularies and normalization tables. E5 uses short byte-prefix matches in its precompiled map. Complex grapheme clusters may differ from the reference tokenizer. These fixed graphs and FP32 kernels do not guarantee exact agreement. One of 200 reranker evaluation pairs exceeded the absolute logit error limit of 0.01 against the original model in both Go and ONNX Runtime.
