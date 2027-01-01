//go:build integration && minilm && goexperiment.simd && (amd64.v3 || arm64)

package model

import (
	"bytes"
	"encoding/json/v2"
	"math"
	"os"
	"os/exec"
	"slices"
	"strings"
	"testing"
)

func TestMiniLMReference(t *testing.T) {
	tok, err := TokenizerFrom(os.Getenv("MINILM_TOKENIZER"))
	if err != nil {
		t.Fatal(err)
	}
	m, err := Load("out/minilm.bin")
	if err != nil {
		t.Fatal(err)
	}
	cases := []Request{
		{"雨の日", []string{"晴れ", "雨の日", "rain", "雨の日"}},
		{"  full  width ", []string{"ＡＢＣ", " a\t b\n", "", "猫と犬", "français"}},
		{"猫", []string{strings.Repeat("猫", 124), strings.Repeat("猫", 125), strings.Repeat("猫", 126)}},
		{"海 <mask> 駅", []string{"<s>abc</s>", "a  <mask> b", "a▁b", "猫<unk>犬"}},
	}
	if path := os.Getenv("MINILM_REQUEST"); path != "" {
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		var request Request
		if err := json.Unmarshal(data, &request); err != nil {
			t.Fatal(err)
		}
		cases = append(cases, request)
	}
	for index, q := range cases {
		raw, err := json.Marshal(q)
		if err != nil {
			t.Fatal(err)
		}
		cmd := exec.CommandContext(t.Context(), "python", "reference.py", "minilm")
		cmd.Stdin = bytes.NewReader(raw)
		cmd.Stderr = os.Stderr
		data, err := cmd.Output()
		if err != nil {
			t.Fatal(err)
		}
		var ref struct {
			IDs, Mask        []int64
			Mean, Embeddings [][]float64
			Scores           []float64
			Order            []int
		}
		if err = json.Unmarshal(data, &ref); err != nil {
			t.Fatal(err)
		}
		ids, mask, n := tok.batch(t.Context(), q)
		if !slices.Equal(ids, ref.IDs) || !slices.Equal(mask, ref.Mask) {
			t.Fatal("token mismatch", n, len(ref.IDs))
		}
		if n > 128 || index == 2 && n != 128 {
			t.Fatal("length", n)
		}
		var s Scratch
		means, err := m.Mean(t.Context(), &s, ids, mask, n)
		if err != nil {
			t.Fatal(err)
		}
		got, err := predict(t.Context(), m, tok, &s, q)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got.Order, ref.Order) {
			t.Fatal("order", got.Order, ref.Order)
		}
		var peak [3]float64
		check := func(k int, a float32, b float64) {
			d := math.Abs(float64(a) - b)
			peak[k] = max(peak[k], d)
			if !(d <= 1e-5+1e-4*math.Abs(b)) {
				t.Fatal("mismatch", k, a, b)
			}
		}
		for i, row := range got.Embeddings {
			for j, v := range row {
				check(0, means[i*width+j], ref.Mean[i][j])
				check(1, v, ref.Embeddings[i][j])
			}
		}
		for i, v := range got.Scores {
			check(2, v, ref.Scores[i])
		}
		t.Log("length and peak mean, normalized, score errors", n, peak)
	}
}
