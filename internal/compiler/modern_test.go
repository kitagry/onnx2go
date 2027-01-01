package compiler

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
)

func TestModernGraph(t *testing.T) {
	raw := fixedModel(t, "MODERNBERT_ONNX")
	m, err := Decode(raw)
	if err != nil {
		t.Fatal(err)
	}
	p, err := Analyze(m)
	if err != nil {
		t.Fatal(err)
	}
	if len(p.Encoder.Layers) != 22 || !slices.Equal(p.Shapes["logits"], []string{"batch_size", "sequence_length", "50368"}) {
		t.Fatal("invalid encoder")
	}
	for i, l := range p.Encoder.Layers {
		if l.Local != (i%3 != 0) {
			t.Fatalf("layer %d mask", i)
		}
	}
	for _, op := range []string{"Not", "Erf", "Sin", "Split", "Transpose", "LessOrEqual"} {
		t.Run(op, func(t *testing.T) {
			for _, n := range m.Graph.Nodes {
				if n.Op == op {
					n.Op = "Identity"
					defer func() { n.Op = op }()
					if _, err := Analyze(m); err == nil {
						t.Fatal("accepted altered graph")
					}
					return
				}
			}
			t.Fatal("missing op")
		})
	}
	weights := p.Constants[p.Encoder.Fields[0]].Raw
	i := bytes.Index(raw, weights)
	if len(weights) == 0 || i < 0 {
		t.Fatal("missing embedding weights")
	}
	raw[i] ^= 1
	var hint bytes.Buffer
	if err := GeneratePackageWithHints(raw, filepath.Join(t.TempDir(), "model"), nil, &hint); err == nil || !strings.Contains(err.Error(), "checksum") || hint.Len() != 0 {
		t.Fatalf("changed weights: %v %s", err, hint.String())
	}
}

func TestModernKernels(t *testing.T) {
	if runtime.GOARCH != "amd64" {
		t.Skip("amd64 dispatch")
	}
	dir := t.TempDir()
	for name, src := range map[string][]byte{
		"kernels.go": kernels(768, 64, 8, false, true),
		"model.go":   []byte("package model\nconst width,headWidth,expansion=768,64,3\n"),
	} {
		if err := os.WriteFile(filepath.Join(dir, name), bytes.Replace(src, []byte("package main"), []byte("package model"), 1), 0600); err != nil {
			t.Fatal(err)
		}
	}
	cmd := exec.Command("go", "test", "-count=1", filepath.Join(dir, "model.go"), filepath.Join(dir, "kernels.go"), filepath.Join(dir, "kernels_amd64_test.go"))
	test, err := os.ReadFile("testdata/kernels_amd64_test.go")
	if err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(filepath.Join(dir, "kernels_amd64_test.go"), test, 0600); err != nil {
		t.Fatal(err)
	}
	cmd.Env = append(os.Environ(), "GOEXPERIMENT=simd", "GOAMD64=v3", "CGO_ENABLED=0", "GOFLAGS=", "GOWORK=off")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("%s: %v", out, err)
	}
}

func TestModernEmbedding(t *testing.T) {
	data := make([]float32, 32*768)
	for i := range data {
		data[i] = float32(i)
	}
	for _, raw := range []bool{false, true} {
		table := &Tensor{Kind: 1, Dims: []int64{32, 768}, Floats: data}
		if raw {
			table.Raw, _ = binary.Append(nil, binary.LittleEndian, data)
			table.Floats = nil
		}
		w := packer{data: make([]byte, 64)}
		if ref := w.modernEmbedding(table); ref != "w[16:24592]" {
			t.Fatal(ref)
		}
		for i, x := range data {
			id, d := i/768, i%768
			offset := 16 + (id/16*768+d)*16 + id%16
			if math.Float32frombits(binary.LittleEndian.Uint32(w.data[4*offset:])) != x {
				t.Fatal(i)
			}
		}
	}
}

func TestFixedModelWithoutTokenizer(t *testing.T) {
	req := modelRequirements{name: "example", checksum: "bad"}
	if req.verify(nil) == nil {
		t.Fatal("missing checksum validation")
	}
}
