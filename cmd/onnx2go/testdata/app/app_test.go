package app

import (
	"example.org/app/internal/my-model"
	"example.org/app/internal/search"
	"example.org/app/other"
	"testing"
)

var _ mymodel.Tensor
var _ custom.Tensor

func TestImport(t *testing.T) {
	m, e := search.Load("internal/search/weights.bin")
	if e != nil {
		t.Fatal(e)
	}
	v, e := m.Run(t.Context(), search.Input{X: search.Tensor{Rows: 1, Cols: 2, Data: []float32{-1, 3}}})
	if e != nil || v.Z.Data[1] != 3 {
		t.Fatal(v, e)
	}
}
