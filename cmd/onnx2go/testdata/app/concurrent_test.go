package app

import (
	"example.org/library/model"
	"slices"
	"testing"
)

func TestConcurrentRun(t *testing.T) {
	m, err := model.Load("../library/model/weights.bin")
	if err != nil {
		t.Fatal(err)
	}
	for i := 1; i <= 8; i++ {
		t.Run("shared", func(t *testing.T) {
			t.Parallel()
			x := float32(i)
			in := model.Input{X: model.Tensor{Rows: 1, Cols: 2, Data: []float32{-x, x}}}
			out, err := m.Run(t.Context(), in)
			if err != nil {
				t.Fatal(err)
			}
			if out.Z.Rows != 1 || out.Z.Cols != 2 || !slices.Equal(out.Z.Data, []float32{0, x}) {
				t.Fatalf("ReLU(%v) = %+v, want [0 %v]", in.X.Data, out.Z, x)
			}
		})
	}
}
