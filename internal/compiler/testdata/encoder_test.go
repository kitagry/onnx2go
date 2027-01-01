package model

import (
	"math"
	"testing"
)

func fixture(t testing.TB) (*Model, Input) {
	t.Helper()
	m, err := Load("out/model.bin")
	if err != nil {
		t.Fatal(err)
	}
	return m, Input{
		InputIds:      Tensor[int64]{[]int{1, 7}, []int64{1, 2, 1, 0, 2, 1, 0}},
		AttentionMask: Tensor[int64]{[]int{1, 7}, []int64{1, 1, 0, 1, 1, 1, 0}},
	}
}

func TestRun(t *testing.T) {
	m, in := fixture(t)
	for range 8 {
		t.Run("shared", func(t *testing.T) {
			t.Parallel()
			out, err := m.Run(t.Context(), in)
			if err != nil || len(out.Logits.Data) != 1 || !(math.Abs(float64(out.Logits.Data[0])-1.9244157) < 1e-5) {
				t.Fatal(out, err)
			}
		})
	}
}

func BenchmarkEncoder(b *testing.B) {
	m, in := fixture(b)
	for b.Loop() {
		if _, err := m.Run(b.Context(), in); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkEncoderTokens(b *testing.B) {
	m, in := fixture(b)
	var scratch Scratch
	for b.Loop() {
		if _, err := m.RunTokens(b.Context(), &scratch, in.InputIds.Data, in.AttentionMask.Data, in.InputIds.Shape[1]); err != nil {
			b.Fatal(err)
		}
	}
}
