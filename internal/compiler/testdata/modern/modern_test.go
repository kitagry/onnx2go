package model

import (
	"context"
	"math"
	"slices"
	"testing"
)

func TestSharedEmbedding(t *testing.T) {
	m := Model{embed: make([]float32, vocabulary*width)}
	ids := []int{0, 15, 16, 31, 32, vocabulary - 1}
	for _, id := range ids {
		m.embed[(id/16*width+id%width)*16+id%16] = float32(id + 1)
	}
	for _, rows := range []int{1, 2, 3, 4, 5, 6} {
		size := (rows + 3) / 4 * 4
		x := make([]float32, size*width)
		out := make([]float32, size*vocabulary)
		for i, id := range ids[:rows] {
			row := x[i*width : (i+1)*width]
			m.lookup(row, id, 0, 0)
			if row[id%width] != float32(id+1) {
				t.Fatalf("lookup %d", id)
			}
		}
		decoder(x, m.embed, nil, out)
		for i, id := range ids[:rows] {
			for j, v := range out[i*vocabulary : (i+1)*vocabulary] {
				var want float32
				if id == j {
					want = float32((id + 1) * (id + 1))
				}
				if v != want {
					t.Fatalf("row %d id %d: %g", i, j, v)
				}
			}
		}
	}
}

func TestLocalAttention(t *testing.T) {
	const n = 513
	q := make([]float32, 3*n*width)
	mask := make([]int64, n)
	for i := range q {
		q[i] = float32(i*31%97-48) / 37
	}
	for _, allMasked := range []bool{true, false} {
		if !allMasked {
			for i := range mask {
				mask[i] = 1
			}
		}
		y := make([]float32, n*width)
		attendHeads(q, y, mask, false, true, true, 0, 1)
		for _, j := range []int{72, 73, 80, 95, 96, 193, 256, 319, 320, 321, 512} {
			scores := make([]float32, (n+lanes-1)/lanes*lanes)
			values := make([][headWidth]float32, n)
			peak := float32(-math.MaxFloat32)
			for i := range n {
				if allMasked || (i >= j-64 && i <= j+64) {
					copy(values[i][:], q[i*3*width+2*width:])
				}
				score := float32(-math.MaxFloat32)
				if !allMasked && i >= j-64 && i <= j+64 {
					var v vector
					for k := range headWidth {
						v = splat(q[j*3*width+k]).MulAdd(splat(q[i*3*width+width+k]), v)
					}
					var tmp [lanes]float32
					v.Mul(splat(.124999993)).Store(tmp[:])
					score = tmp[0]
				}
				peak = max(peak, score)
				scores[i] = score
			}
			softmax(scores, n, peak)
			want := make([]float32, headWidth)
			for start := 0; start < n; start += 256 {
				var part [headWidth]float32
				end := min(start+256, n)
				vectorAV(values[start:end], scores[start:end], part[:])
				for k, v := range part {
					want[k] += v
				}
			}
			if !slices.Equal(want, y[j*width:j*width+headWidth]) {
				t.Fatalf("row %d all masked %t", j, allMasked)
			}
		}
	}
}

func TestRunRejectsInvalidInput(t *testing.T) {
	m := new(Model)
	good := Tensor[int64]{Shape: []int{1, 1}, Data: []int64{1}}
	for _, bad := range []Tensor[int64]{{Shape: []int{1, 2}, Data: []int64{0, 1}}, {Shape: good.Shape, Data: []int64{-1}}, {Shape: good.Shape, Data: []int64{vocabulary}}} {
		if _, err := m.Run(context.Background(), Input{bad, good}); err == nil {
			t.Fatal("accepted invalid input")
		}
	}
}

func TestAttentionBounds(t *testing.T) {
	const block = 4 * lanes
	for _, n := range []int{1, block - 1, block, block + 1, maxLength - 1, maxLength} {
		mask := make([]int64, n)
		q := make([]float32, n*3*width)
		y := make([]float32, n*width)
		for j := range n {
			mask[j] = 1
			q[(j*3+2)*width] = 1
		}
		attendHeads(q, y, mask, false, true, true, 0, 1)
		for _, j := range []int{0, n - 1} {
			if math.Abs(float64(y[j*width])-1) > 1e-5 {
				t.Fatalf("length %d, row %d: %g", n, j, y[j*width])
			}
		}
	}
}

func TestModernNorm(t *testing.T) {
	x, scale := make([]float32, width), make([]float32, width)
	for i := range width {
		x[i] = float32(i*97%389-150) / 37
		scale[i] = float32(i%11+1) / 17
	}
	norm(x, scale, x)
	want := []float32{-.1017877, -.101973854, -.0005585074, .20245838, .5070768, -.3090639, -.004969216, .400727}
	if !slices.Equal(x[:len(want)], want) {
		t.Fatal(x[:len(want)])
	}
}

func TestCanceledLogits(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	m := &Model{end: make([]float32, width), head: make([]float32, width*width), hn: make([]float32, width)}
	x, z, y := make([]float32, 4*width), make([]float32, 4*width), make([]float32, 4*width)
	allocs := testing.AllocsPerRun(3, func() {
		out, err := m.logits(ctx, x, z, y, 4)
		if err != context.Canceled || out != nil {
			t.Fatalf("canceled logits: %v", err)
		}
	})
	if allocs != 0 {
		t.Errorf("allocated on cancellation: %g", allocs)
	}
}

func TestMaskedWindows(t *testing.T) {
	const n = 513
	mask := make([]int64, n)
	mask[128], mask[384] = 1, 1
	q, y := make([]float32, n*3*width), make([]float32, n*width)
	for _, sign := range []float32{1, -1} {
		for i := range n {
			for h := range 2 {
				q[i*3*width+2*width+h*headWidth] = sign * float32((h+1)*(1+i%7))
			}
		}
		attendHeads(q, y, mask, false, true, true, 0, 2)
		for _, j := range []int{0, 63, 64, 128, 192, 193, 256, 319, 320, 384, 448, 449, 512} {
			_, _, empty := window(mask, j)
			if empty != (j < 64 || j > 192 && j < 320 || j > 448) {
				t.Fatal(j)
			}
			for h := range 2 {
				want := float32(0)
				if empty {
					for i := 0; i < n; i += 256 {
						var partial float32
						for k := i; k < min(i+256, n); k++ {
							v := q[k*3*width+2*width+h*headWidth]
							partial = float32(math.FMA(float64(v), float64(float32(1.0/n)), float64(partial)))
						}
						want += partial
					}
				} else {
					source := 128
					if j > 256 {
						source = 384
					}
					want = q[source*3*width+2*width+h*headWidth]
				}
				if got := y[j*width+h*headWidth]; got != want {
					t.Fatalf("row %d head %d got %g want %g", j, h, got, want)
				}
			}
		}
	}
}
