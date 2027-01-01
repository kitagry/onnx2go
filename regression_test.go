//go:build integration && !e5 && goexperiment.simd && (amd64.v3 || arm64)

package model

import (
	"encoding/csv"
	"encoding/json/v2"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"testing"
)

func TestRegression(t *testing.T) {
	dir := os.Getenv("VALIDATION")
	if dir == "" {
		t.Skip("set VALIDATION for paired regression")
	}
	var groups [][]struct {
		Query, Doc string
		IDs        []int64
	}
	data, e := os.ReadFile(filepath.Join(dir, "pairs.json"))
	if e != nil {
		t.Fatal(e)
	}
	if e = json.Unmarshal(data, &groups); e != nil {
		t.Fatal(e)
	}
	f, e := os.Open(filepath.Join(dir, "baseline.csv"))
	if e != nil {
		t.Fatal(e)
	}
	defer f.Close()
	rows, e := csv.NewReader(f).ReadAll()
	if e != nil || len(rows) != 215 {
		t.Fatal("invalid baseline", e)
	}
	tok, e := TokenizerFrom(os.Getenv("TOKENIZER"))
	if e != nil {
		t.Fatal(e)
	}
	m, e := Load("out/model.bin")
	if e != nil {
		t.Fatal(e)
	}
	k := 1
	var peak [6]float64
	var exceeded [6]int
	for g, group := range groups {
		q := Request{Query: group[0].Query}
		for _, p := range group {
			q.Docs = append(q.Docs, p.Doc)
		}
		ids, mask, n := tok.batch(t.Context(), q)
		got, e := predict(t.Context(), m, tok, new(Scratch), q)
		if e != nil {
			t.Fatal(e)
		}
		want := make([]float32, len(group))
		for i, p := range group {
			row := rows[k]
			k++
			if row[0] != strconv.Itoa(g) || row[1] != strconv.Itoa(i) || row[3] != strconv.Itoa(n) || p.Query != q.Query || len(p.IDs) > n {
				t.Fatal("group", g, i)
			}
			for j := range n {
				id, keep := int64(3), int64(0)
				if j < len(p.IDs) {
					id, keep = p.IDs[j], 1
				}
				if ids[i*n+j] != id || mask[i*n+j] != keep {
					t.Fatal("token", g, i, j)
				}
			}
			for j, col := range []int{4, 6, 5, 7, 8, 9} {
				ref, e := strconv.ParseFloat(row[col], 64)
				v := float64(got.Logits[i])
				if j%2 == 1 {
					v = got.Scores[i]
				}
				if j == 0 {
					want[i] = float32(ref)
				}
				d := math.Abs(v - ref)
				if e != nil || math.IsInf(d, 0) || math.IsNaN(d) {
					t.Fatal("invalid number")
				}
				peak[j] = max(peak[j], d)
				if d > 1e-5+1e-4*math.Abs(ref) {
					exceeded[j]++
				}
			}
		}
		if !slices.Equal(got.Order, Rank(want)) {
			t.Fatal("order", g)
		}
	}
	t.Log("peak and excess counts (Go, ORT, official logit/probability)", peak, exceeded)
	if k != len(rows) || exceeded[0]+exceeded[1]+exceeded[2]+exceeded[3] != 0 {
		t.Fatal("regression")
	}
}
func BenchmarkRerank(b *testing.B) {
	tok, e := TokenizerFrom(os.Getenv("TOKENIZER"))
	if e != nil {
		b.Fatal(e)
	}
	m, e := Load("out/model.bin")
	if e != nil {
		b.Fatal(e)
	}
	q := Request{"first", []string{"first", "second document", "first"}}
	var s Scratch
	if _, e = predict(b.Context(), m, tok, &s, q); e != nil {
		b.Fatal(e)
	}
	b.ReportAllocs()
	for b.Loop() {
		if _, e = predict(b.Context(), m, tok, &s, q); e != nil {
			b.Fatal(e)
		}
	}
}
