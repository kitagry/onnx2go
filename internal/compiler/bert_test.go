package compiler

import (
	"slices"
	"testing"
)

func TestBERTEmbeddings(t *testing.T) {
	for _, tc := range []struct {
		name   string
		change func(matcher)
	}{
		{"variable vocabulary", nil},
		{"empty vocabulary", func(m matcher) { m.Constants["words"].Dims[0] = 0 }},
		{"wrong width", func(m matcher) { m.Constants["words"].Dims = []int64{384, 19} }},
		{"wrong type", func(m matcher) { m.Constants["words"].Kind = 7 }},
		{"wrong rank", func(m matcher) { m.Constants["words"].Dims = []int64{19} }},
		{"missing table", func(m matcher) { delete(m.Constants, "words") }},
		{"wrong segment count", func(m matcher) { m.Constants["types"].Dims[0] = 1 }},
		{"short positions", func(m matcher) { m.Constants["pos"].Dims[0] = 511 }},
		{"wrong ids", func(m matcher) { m.source["word"].In[1] = "attention_mask" }},
		{"wrong operation", func(m matcher) { m.source["sum"].Op = "Mul" }},
		{"wrong positions", func(m matcher) { m.Constants["indices"].Ints[17] = 16 }},
		{"wrong sequence source", func(m matcher) { m.source["shape"].In[0] = "token_type_ids" }},
		{"wrong slice step", func(m matcher) { m.source["slice"].In[4] = "zero" }},
		{"wrong dimension", func(m matcher) { m.Constants["axis"].Ints[0] = 0 }},
		{"wrong axis type", func(m matcher) { m.source["length"].Attr[0].Kind = 1 }},
		{"wrong axis", func(m matcher) { m.source["length"].Attr[0].I = 1 }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := matcher{Plan: &Plan{Constants: map[string]*Tensor{}}, source: map[string]*Node{}, search: true, miniLM: true}
			for key, rows := range map[string]int64{"words": 19, "types": 2, "pos": 512} {
				m.Constants[key] = &Tensor{Kind: 1, Dims: []int64{rows, 384}}
			}
			indices := make([]int64, 512)
			for i := range indices {
				indices[i] = int64(i)
			}
			m.Constants["indices"] = &Tensor{Kind: 7, Dims: []int64{1, 512}, Ints: indices}
			m.Constants["axis"] = &Tensor{Kind: 7, Ints: []int64{1}}
			for i, key := range []string{"zero", "one"} {
				m.Constants[key] = &Tensor{Kind: 7, Dims: []int64{1}, Ints: []int64{int64(i)}}
			}
			node := func(out, op string, in ...string) { m.source[out] = &Node{Op: op, In: in, Out: []string{out}} }
			node("shape", "Shape", "input_ids")
			node("length", "Gather", "shape", "axis")
			m.source["length"].Attr = []*Attribute{{Name: "axis", Kind: 2}}
			node("end", "Unsqueeze", "length", "zero")
			node("slice", "Slice", "indices", "zero", "end", "one", "one")
			node("word", "Gather", "words", "input_ids")
			node("typ", "Gather", "types", "token_type_ids")
			node("position", "Gather", "pos", "slice")
			node("sum", "Add", "word", "typ")
			node("x", "Add", "sum", "position")
			if tc.change != nil {
				tc.change(m)
				defer func() {
					if _, ok := recover().(invalid); !ok {
						t.Fatal("expected invalid embedding graph")
					}
				}()
			}
			if got := m.embeddings("x", true); !slices.Equal(got, []string{"words", "types", "pos"}) {
				t.Fatal(got)
			}
		})
	}
}

func TestBERTMode(t *testing.T) {
	if _, err := analyze(example(), true); err == nil {
		t.Fatal("accepted matrix as BERT")
	}
	p := &Plan{
		Encoder:   &Encoder{BERT: true, MiniLM: true, Fields: []string{"word", "type", "pos", "scale", "bias"}},
		Constants: map[string]*Tensor{"word": {Kind: 1, Dims: []int64{30522, 384}}},
		Outputs:   []string{"last_hidden_state"},
	}
	if p.modelRequirements() != (modelRequirements{}) {
		t.Fatal("selected fixed model")
	}
	for i, k := range p.Encoder.Fields {
		rows := []int64{19, 2, 512, 1, 1}[i]
		p.Constants[k] = &Tensor{Kind: 1, Dims: []int64{rows, 384}, Raw: make([]byte, 4*rows*384)}
	}
	files := map[string][]byte{}
	if err := encoderFiles(files, p, "model"); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"cmd/search/main.go", "pool.go", "token.go", "tokenfile.go", "search_text.go", "bge.go", "batch.go", "cmd/rerank/main.go"} {
		if _, ok := files[name]; ok {
			t.Fatal(name)
		}
	}
	for _, name := range []string{"out/bert.bin", "search.go", "standard.go", "plan_gen.go"} {
		if len(files[name]) == 0 {
			t.Fatal(name)
		}
	}
}
