//go:build integration && e5 && goexperiment.simd && (amd64.v3 || arm64)

package model

import (
	"bytes"
	"encoding/json/v2"
	"fmt"
	"math"
	"os"
	"os/exec"
	"runtime"
	"slices"
	"strings"
	"testing"
)

func TestEmbedding(t *testing.T) {
	tok, err := TokenizerFrom(os.Getenv("E5_TOKENIZER"))
	if err != nil {
		t.Fatal(err)
	}
	m, err := Load("out/e5.bin")
	if err != nil {
		t.Fatal(err)
	}
	q := Request{"rain", []string{"rain", "sun", "rain"}}
	r, err := predict(t.Context(), m, tok, new(Scratch), q)
	if err != nil {
		t.Fatal(err)
	}
	if len(r.Embeddings) != 4 || !slices.Equal(r.Embeddings[1], r.Embeddings[3]) || r.Scores[0] != r.Scores[2] || slices.Index(r.Order, 0) > slices.Index(r.Order, 2) {
		t.Fatal("ranking")
	}
	for _, v := range r.Embeddings {
		var norm float64
		for _, x := range v {
			norm += float64(x) * float64(x)
		}
		if len(v) != 384 || !(math.Abs(norm-1) < 1e-5) {
			t.Fatal(norm)
		}
	}
}

func TestE5Reference(t *testing.T) {
	if os.Getenv("REFERENCE") != "1" {
		t.Skip("set REFERENCE=1")
	}
	tok, e := TokenizerFrom(os.Getenv("E5_TOKENIZER"))
	if e != nil {
		t.Fatal(e)
	}
	m, e := Load("out/e5.bin")
	if e != nil {
		t.Fatal(e)
	}
	cases := []Request{
		{"\u96e8\u306e\u65e5", []string{"\u96e8\u5929\u3067\u3059", "\u6674\u308c", "\u96e8\u5929\u3067\u3059"}},
		{"\uff21\uff22\u3000\uff76\uff9e", []string{"", "\u304b\u3099\n  e\u0301", "\U0001fae0\U0001fae0\u732b", "<mask>\u732b<unk>abc", "\t   \n", "\u2460\u3231\uff11"}},
		{"", []string{strings.Repeat("\u732b", 506), strings.Repeat("\u98a8", 507), strings.Repeat("\u98a8", 508)}},
		{"\u6771\u4eac <mask> \u99c5", []string{"\uff21\uff22\uff76\uff9e\u304b\u3099e\u0301", "\u6771\u4eac  <mask>  \u99c5", "<s><mask> </s>", "\uff8a\uff9f\n\u3072\u309a"}},
		{"\u6d77", []string{"\u7a7a", "\u5c71"}},
	}
	names := []string{"duplicate", "normalization", "boundary", "special", "holes"}
	for i, q := range cases {
		checkE5(t, m, tok, q, names[i])
	}
}

func TestE5File(t *testing.T) {
	path := os.Getenv("E5_REQUEST")
	if path == "" || os.Getenv("REFERENCE") != "1" {
		t.Skip("set E5_REQUEST and REFERENCE=1")
	}
	data, e := os.ReadFile(path)
	if e != nil {
		t.Fatal(e)
	}
	var q Request
	if e = json.Unmarshal(data, &q); e != nil {
		t.Fatal(e)
	}
	if len(q.Docs) < 1 || len(q.Docs) > 10 {
		t.Fatal("expected 1 to 10 documents")
	}
	tok, e := TokenizerFrom(os.Getenv("E5_TOKENIZER"))
	if e != nil {
		t.Fatal(e)
	}
	m, e := Load("out/e5.bin")
	if e != nil {
		t.Fatal(e)
	}
	checkE5(t, m, tok, q, "file")
}

func checkE5(t *testing.T, m *Model, tok *Tokenizer, q Request, name string) {
	t.Helper()
	raw, err := json.Marshal(q)
	if err != nil {
		t.Fatal(err)
	}
	cmd := exec.CommandContext(t.Context(), "python", "reference.py", "e5")
	if name == "holes" {
		cmd.Args = append(cmd.Args, "holes")
	}
	cmd.Stdin = bytes.NewReader(raw)
	cmd.Stderr = os.Stderr
	data, err := cmd.Output()
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		IDs, Mask  []int64
		Embeddings [][]float64
		Scores     []float64
		Order      []int
	}
	if err = json.Unmarshal(data, &ref); err != nil {
		t.Fatal(err)
	}
	ids, mask, n := tok.batch(t.Context(), q)
	if name == "holes" {
		mask[0] = 0
		mask[n+1] = 0
	}
	if !slices.Equal(ids, ref.IDs) || !slices.Equal(mask, ref.Mask) {
		for j, v := range ids {
			if j >= len(ref.IDs) || ref.IDs[j] != v {
				t.Log("first mismatch", j)
				break
			}
		}
		t.Fatalf("%s token mismatch %d/%d", name, len(ids), len(ref.IDs))
	}
	if name == "boundary" && (n != 512 || mask[2*n-1] != 0 || mask[3*n-1] != 1 || !slices.Equal(ids[2*n:3*n], ids[3*n:])) {
		t.Fatal("truncation")
	}
	v, err := m.RunTokens(t.Context(), new(Scratch), ids, mask, n)
	if err != nil {
		t.Fatal(err)
	}
	result := finish(v)
	if len(ref.Embeddings) != len(q.Docs)+1 || len(ref.Scores) != len(q.Docs) || len(result.Embeddings) != len(ref.Embeddings) || len(result.Scores) != len(ref.Scores) || !slices.Equal(result.Order, ref.Order) {
		t.Fatal("ranking mismatch", name, err, result.Order, ref.Order)
	}
	var vector, similarity float64
	check := func(a, b float64, peak *float64) {
		diff := math.Abs(a - b)
		*peak = max(*peak, diff)
		if math.IsInf(b, 0) || !(diff <= 1e-5+1e-4*math.Abs(b)) {
			t.Fatalf("%s difference %g", name, diff)
		}
	}
	for j, v := range ref.Embeddings {
		if len(v) != 384 || len(result.Embeddings[j]) != len(v) {
			t.Fatal("width")
		}
		for k, x := range v {
			check(float64(result.Embeddings[j][k]), x, &vector)
		}
	}
	for j, v := range ref.Scores {
		check(float64(result.Scores[j]), v, &similarity)
	}
	t.Logf("%s rows=%d length=%d ids=%d vector_max=%g similarity_max=%g order=%v", name, len(ref.Embeddings), n, len(ids), vector, similarity, result.Order)
}

func TestMaskedPooling(t *testing.T) {
	m, e := Load("out/e5.bin")
	if e != nil {
		t.Fatal(e)
	}
	s := new(Scratch)
	if _, err := m.RunTokens(t.Context(), s, []int64{0, 2}, []int64{0, 0}, 2); err == nil {
		t.Error("accepted empty mask")
	}
	ids := []int64{0, 10, 11, 2, 0, 12, 13, 2}
	mask := []int64{0, 1, 1, 1, 1, 0, 1, 0}
	a, e := m.RunTokens(t.Context(), s, ids, mask, 4)
	if e != nil {
		t.Fatal(e)
	}
	for i, v := range mask {
		if v == 0 {
			ids[i] = 42
		}
	}
	b, e := m.RunTokens(t.Context(), s, ids, mask, 4)
	if e != nil || !slices.Equal(a, b) {
		t.Fatal("masked tokens changed the result", e)
	}
}

func BenchmarkE5(b *testing.B) {
	tok, err := TokenizerFrom(os.Getenv("E5_TOKENIZER"))
	if err != nil {
		b.Fatal(err)
	}
	m, err := Load("out/e5.bin")
	if err != nil {
		b.Fatal(err)
	}
	for _, size := range []int{3, 10} {
		q := Request{Query: "\u96e8\u306e\u65e5"}
		for i := range size {
			q.Docs = append(q.Docs, strings.Repeat("\u98a8\u3068\u96e8", i+1))
		}
		ids, mask, n := tok.batch(b.Context(), q)
		scratch := new(Scratch)
		if _, err = predict(b.Context(), m, tok, scratch, q); err != nil {
			b.Fatal(err)
		}
		b.Run(fmt.Sprintf("B%d-S%d", size+1, n), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				if _, err := predict(b.Context(), m, tok, scratch, q); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportMetric(float64(cap(scratch.buf)*4), "scratch-B")
		})
		b.Run(fmt.Sprintf("Encoder-B%d-S%d", size+1, n), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				if _, err := m.RunTokens(b.Context(), scratch, ids, mask, n); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkLoad(b *testing.B) {
	b.ReportAllocs()
	var tok *Tokenizer
	var m *Model
	var err error
	for b.Loop() {
		tok, err = TokenizerFrom(os.Getenv("E5_TOKENIZER"))
		if err != nil {
			b.Fatal(err)
		}
		m, err = Load("out/e5.bin")
		if err != nil {
			b.Fatal(err)
		}
	}
	runtime.KeepAlive(tok)
	runtime.KeepAlive(m)
}
