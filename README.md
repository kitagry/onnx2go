# onnx2go

Generate Go code and packed weights for all ten layers of one Japanese reranker. The generator and tokenizer check the exact input files.

Supply `onnx/model.onnx` and `tokenizer.json` from `hotchpotch/japanese-reranker-xsmall-v2` at revision `de99fd2f16c7b5df1df1bcc1d9ad2c16d88ce93a`. Set `MODEL` and `TOKENIZER` to their paths.

## Build and run

Generation uses Python with ONNX 1.24.0 and NumPy 2.6.0, plus gofmt.
Use Go 1.27 on amd64 with the SIMD experiment and a v3 or v4 CPU.

```sh
python generate.py "$MODEL"
export CGO_ENABLED=0 GOEXPERIMENT=simd GOAMD64=v3
TOKENIZER="$TOKENIZER" go test ./...
go build -buildvcs=false -trimpath -o out/rerank .
echo '{"Query":"first","Docs":["first","second"]}' |
  out/rerank -tokenizer "$TOKENIZER" -weights out/model.bin
```

The binary uses pure Go tokenization and inference. It needs only the tokenizer and generated weights at runtime. Python and ONNX Runtime are unnecessary. `Logits` and sigmoid `Scores` follow input order. `Order` contains zero-based indices sorted by descending logit with stable ties.

## Optional reference test

With NumPy 2.6.0, tokenizers 0.21.4 and onnxruntime 1.32.0 installed for `python`, run after generation with the same Go settings.

```sh
MODEL="$MODEL" TOKENIZER="$TOKENIZER" REFERENCE=1 go test -count=1 -run '^TestReference$' .
```

This test computes references from the supplied files for synthetic Japanese pairs. Token IDs and masks must match exactly. Logits must be finite with absolute error at most `1e-5 + 1e-4 * abs(ORT logit)`.

## Limits

Use 1 to 10 documents. Each pair is truncated to 256 tokens including special tokens. Input text is tokenized before truncation. The fixed graph and FP32 SIMD approximations do not guarantee exact agreement. One of 200 evaluation pairs exceeded the absolute logit error limit of 0.01 against the original model in both Go and ONNX Runtime.
