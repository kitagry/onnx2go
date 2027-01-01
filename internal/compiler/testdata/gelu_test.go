package model

import (
	"math"
	"testing"
)

func TestFinite(t *testing.T) {
	for _, v := range []float32{0, math.MaxFloat32, -math.MaxFloat32} {
		if !allFinite(splat(v)) {
			t.Fatal(v)
		}
	}
}

func TestNonfinite(t *testing.T) {
	for _, v := range []float32{float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1))} {
		t.Run("gelu", func(t *testing.T) {
			defer func() {
				if recover() != "non-finite GELU input" {
					t.Fatal("expected rejection")
				}
			}()
			var x [lanes]float32
			x[lanes-1] = v
			fastGelu(loadVec(x[:]))
		})
	}
}
