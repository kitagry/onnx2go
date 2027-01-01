//go:build integration && (e5 || minilm) && goexperiment.simd && (amd64.v3 || arm64)

package model

import "testing"

func TestRaw(t *testing.T) {
	path, prefix := "out/e5.bin", "E5_"
	if miniLM {
		path, prefix = "out/minilm.bin", "MINILM_"
	}
	m, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	in := Input{InputIds: tokens(1, 2, 3, 1, 2, 0), AttentionMask: tokens(1, 1, 1, 1, 1, 0)}
	if _, err = m.Run(t.Context(), in); err == nil {
		t.Fatal("missing token types")
	}
	in.TokenTypeIds = tokens(0, 1, 0, 1, 0, 0)
	checkRaw(t, m, in, func(out Output) Tensor[float32] { return out.LastHiddenState }, []int{2, 3, 384}, prefix)
}

func TestHiddenStorage(t *testing.T) {
	path := "out/e5.bin"
	if miniLM {
		path = "out/minilm.bin"
	}
	m, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	var scratch Scratch
	out, err := m.execute(t.Context(), &scratch, []int64{1, 2}, []int64{1, 1}, []int64{0, 0}, 2, true)
	if err != nil {
		t.Fatal(err)
	}
	first := out[0]
	scratch.buf[0] = first + 1
	if out[0] != first {
		t.Fatal("output aliases scratch")
	}
}
