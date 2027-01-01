package compiler

import (
	"bytes"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/gogo/protobuf/proto"
	"golang.org/x/mod/modfile"
)

func TestStaticEmbedding(t *testing.T) {
	raw := fixedModel(t, "STATIC_MODEL")
	m, err := Decode(raw)
	if err != nil {
		t.Fatal(err)
	}
	p, err := Analyze(m)
	if err != nil {
		t.Fatal(err)
	}
	if p.StaticEmbedding != m.Graph.Weights[0] || !slices.Equal(p.Shapes["sentence_embedding"], []string{"batch_size", "1024"}) {
		t.Fatal(p.Shapes)
	}
	for _, n := range m.Graph.Nodes {
		op := n.Op
		n.Op = "Identity"
		if _, err := Analyze(m); err == nil {
			t.Errorf("accepted replacement of %s", op)
		}
		n.Op = op
	}
	weight := m.Graph.Weights[0]
	data := weight.Raw
	i := bytes.Index(raw, data)
	if len(data) == 0 || i < 0 {
		t.Fatal("missing static embedding weights")
	}
	raw[i] ^= 1
	t.Chdir(t.TempDir())
	if err := Generate(raw, "model"); err == nil || !strings.Contains(err.Error(), "checksum") {
		t.Fatalf("modified model: %v", err)
	}
	weight.Raw = nil
	for name, change := range map[string]func(*Graph, *Graph){
		"mask":             func(g, b *Graph) { g.Nodes[1].In[0] = "input_ids" },
		"axis":             func(g, b *Graph) { g.Nodes[12].Attr[0].T.Raw[0] = 1 },
		"truncated weight": func(g, b *Graph) { g.Weights[0].Raw = g.Weights[0].Raw[:4] },
		"weight":           func(g, b *Graph) { g.Weights[0].Location = 1 },
		"duplicate":        func(g, b *Graph) { g.Nodes[0].Out[0] = "input_ids" },
		"output":           func(g, b *Graph) { g.Outputs[0].Type.Tensor.Kind = 7 },
		"optional":         func(g, b *Graph) { g.Inputs[0].Type.Optional = &OptionalType{} },
		"sparse":           func(g, b *Graph) { b.Sparse = [][]byte{{1}} },
		"capture":          func(g, b *Graph) { b.Inputs[0].Name = "input_ids" },
		"mean":             func(g, b *Graph) { b.Nodes[8].Attr[0].Ints[0] = 1 },
		"condition":        func(g, b *Graph) { b.Nodes[9].In[0] = b.Inputs[1].Name },
		"domain":           func(g, b *Graph) { b.Nodes[7].Domain = "custom" },
		"extra attribute":  func(g, b *Graph) { g.Nodes[4].Attr = []*Attribute{{Name: "batch_dims", Kind: 2, I: 1}} },
		"unknown output":   func(g, b *Graph) { b.Outputs[1].Name = "other" },
		"body":             func(g, b *Graph) { b.Nodes = b.Nodes[:9] },
	} {
		t.Run(name, func(t *testing.T) {
			m := proto.Clone(m).(*Model)
			g := m.Graph
			g.Weights[0].Raw = data
			change(g, g.Nodes[len(g.Nodes)-1].Attr[0].Graph)
			if _, err := Analyze(m); err == nil {
				t.Fatal("accepted invalid graph")
			}
		})
	}
}

func TestLowerRejectsStaticEmbedding(t *testing.T) {
	p := &Plan{StaticEmbedding: &Tensor{}}
	for _, optimize := range []bool{false, true} {
		if _, err := Lower(p, optimize); err == nil {
			t.Errorf("accepted static embedding with optimize=%t", optimize)
		}
	}
}

func TestStaticModule(t *testing.T) {
	raw := fixedModel(t, "STATIC_MODEL")
	t.Chdir(t.TempDir())
	files := map[string]string{"go.mod": "module example.org/app\n\ngo 1.27.0\n", "go.sum": "existing"}
	for path, data := range files {
		if err := os.WriteFile(path, []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
	}
	var hints bytes.Buffer
	if err := GeneratePackageWithHints(raw, "search", nil, &hints); err != nil {
		t.Fatal(err)
	}
	const command = "GOWORK=off go get github.com/gomlx/go-huggingface/tokenizers/hftokenizer@v0.4.58"
	if !strings.HasSuffix(strings.TrimSpace(hints.String()), command) || strings.Contains(hints.String(), "golang.org/x/text") {
		t.Fatal(hints.String())
	}
	hints.Reset()
	if err := GeneratePackageWithHints(raw, "search", nil, &hints); err == nil || hints.Len() != 0 {
		t.Fatal("expected failure without hints", err, hints.String())
	}
	for path, data := range files {
		if got, err := os.ReadFile(path); err != nil || string(got) != data {
			t.Fatal(path, err)
		}
	}
}

func TestStaticLocalTokenizer(t *testing.T) {
	req := (&Plan{StaticEmbedding: &Tensor{}}).modelRequirements()
	const local = "module example.org/test\nrequire github.com/gomlx/go-huggingface v0.4.58\nreplace github.com/gomlx/go-huggingface => ./local\n"
	for _, mod := range []string{local, local + "require golang.org/x/text v0.38.0\n"} {
		f, err := modfile.Parse("go.mod", []byte(mod), nil)
		if err != nil {
			t.Fatal(err)
		}
		hint := req.hint(f)
		if mod == local {
			if !strings.HasSuffix(hint, "GOWORK=off go get golang.org/x/text/unicode/norm@v0.38.0") {
				t.Fatal("expected norm hint", hint)
			}
		} else if hint != "" {
			t.Fatal(hint)
		}
	}
}
