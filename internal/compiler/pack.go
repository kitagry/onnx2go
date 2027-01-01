package compiler

import (
	"bytes"
	"crypto/sha256"
	_ "embed"
	"encoding/binary"
	"fmt"
	"maps"
	"math"
	"strings"
	"text/template"
)

//go:embed run.tmpl
var runTemplate string

type block struct {
	keys   [3]string
	packed bool
}
type packer struct {
	tensors map[string]*Tensor
	data    []byte
	refs    map[block]string
}

func (w *packer) ref(pack bool, keys ...string) string {
	id := block{packed: pack}
	copy(id.keys[:], keys)
	if ref, ok := w.refs[id]; ok {
		return ref
	}
	start := len(w.data) / 4
	first := w.tensors[keys[0]]
	if !pack && len(keys) == 1 && len(first.Raw) > 0 {
		w.data = append(w.data, first.Raw...)
	} else {
		rows, cols := 1, 1
		for _, d := range first.Dims {
			cols *= int(d)
		}
		if pack {
			rows = int(first.Dims[0])
			cols /= rows
		}
		stride := cols
		if pack {
			stride = 16
		}
		for _, key := range keys {
			t := w.tensors[key]
			for j := 0; j < cols; j += stride {
				for i := range rows {
					for k := range stride {
						w.data = binary.LittleEndian.AppendUint32(w.data, math.Float32bits(t.float(i*cols+j+k)))
					}
				}
			}
		}
	}
	ref := fmt.Sprintf("w[%d:%d]", start, len(w.data)/4)
	w.refs[id] = ref
	return ref
}
func (w *packer) layer(l Layer) string {
	var fields []string
	add := func(name string, pack bool, ops ...[]string) {
		if len(ops[0]) == 0 {
			return
		}
		for j := range ops[0] {
			keys := []string{}
			for _, op := range ops {
				if len(op) > 0 {
					keys = append(keys, op[j])
				}
			}
			field := name
			if j > 0 {
				field += "Bias"
			}
			fields = append(fields, field+":"+w.ref(pack && j == 0, keys...))
		}
	}
	add("pre", false, l.Pre)
	add("q", true, l.QKV[:]...)
	add("p", true, l.Proj)
	add("scale", false, l.Scale)
	add("a", true, l.In)
	add("b", true, l.Out)
	if l.Frequency != "" {
		fields = append(fields, "freq:"+w.ref(false, l.Frequency), fmt.Sprintf("local:%t", l.Local))
	}
	return "{" + strings.Join(fields, ",") + "}"
}
func encoderFiles(files map[string][]byte, p *Plan, path string) error {
	enc := p.Encoder
	w := packer{tensors: p.Constants, refs: map[block]string{}}
	for _, l := range enc.Layers {
		if l.Frequency != "" {
			w.ref(false, l.Frequency)
		}
	}
	fields, layers := []string{}, []string{}
	for i, k := range enc.Fields {
		if enc.Modern && i == 0 {
			fields = append(fields, w.modernEmbedding(p.Constants[k]))
			continue
		}
		fields = append(fields, w.ref(!enc.Absolute() && i == 3, k))
	}
	for _, l := range enc.Layers {
		layers = append(layers, w.layer(l))
	}
	width, head, eps, binaryName := 256, 64, 1e-5, "model.bin"
	names := []string{"attention", "model"}
	if !enc.BERT {
		names = append(names, "tokenfile")
	}
	if !enc.Modern && !enc.BERT {
		names = append(names, "batch", "pool")
	}
	partialSums := enc.BGE || enc.Modern
	if partialSums {
		names = append(names, "mlas")
		license, err := sources.ReadFile("_runtime/LICENSE-onnxruntime")
		if err != nil {
			return err
		}
		files["LICENSE-onnxruntime"] = license
	} else {
		names = append(names, "standard")
		if !enc.BERT {
			names = append(names, "token")
		}
	}
	if enc.Modern {
		width, binaryName = 768, "modern.bin"
		names = append(names, "modern", "bpe", "nfc", "rope")
	} else if enc.Absolute() {
		width, head, eps, binaryName = 384, 32, 1e-12, "e5.bin"
		names = append(names, "search")
		if enc.Search {
			names = append(names, "search_text")
		}
		if enc.Search && !enc.BGE {
			names = append(names, "normalize")
		}
		if enc.BERT {
			binaryName = "bert.bin"
		} else if enc.BGE {
			names = append(names, "bge")
			binaryName = "bge.bin"
		} else if enc.MiniLM {
			names = append(names, "minilm")
			binaryName = "minilm.bin"
		} else {
			names = append(names, "e5")
		}
	} else {
		names = append(names, "gelu", "finite_amd64", "finite_arm64", "reranker", "api")
	}
	for _, name := range names {
		data, err := sources.ReadFile("_runtime/" + name + ".go")
		if err != nil {
			return err
		}
		_, body, _ := strings.Cut(string(data), "package main")
		files[name+".go"] = []byte("package main" + body)
	}
	var plan strings.Builder
	fmt.Fprintf(&plan, `package main
 import("context";"errors")
 const count=%d
 const checksum="%x"
 const width=%d
 const headWidth=%d
 const epsilon=%g
 const vocabulary=%d
 func bind(w []float32)*Model{return &Model{%s,[]layer{%s}}}
`, len(w.data)/4, sha256.Sum256(w.data), width, head, eps, p.Constants[enc.Fields[0]].Dims[0], strings.Join(fields, ","), strings.Join(layers, ","))
	if enc.BERT {
		plan.WriteString("const miniLM=true\nconst maxLength=512\n")
	}
	tmpl, err := template.New("run").Parse(runTemplate)
	if err != nil {
		return err
	}
	if err = tmpl.Execute(&plan, enc); err != nil {
		return err
	}
	files["plan_gen.go"] = []byte(plan.String())
	files["out/"+binaryName] = w.data
	files["neon_arm64.go"] = kernels(width, head, 4, enc.Absolute(), partialSums)
	files["v3_gen.go"] = kernels(width, head, 8, enc.Absolute(), partialSums)
	files["v4_gen.go"] = kernels(width, head, 16, enc.Absolute(), partialSums)
	if !enc.Absolute() && !enc.Modern {
		library := map[string][]byte{}
		for name, data := range files {
			if strings.HasSuffix(name, ".go") {
				library["ranker/"+name] = bytes.Replace(data, []byte("package main"), []byte("package ranker"), 1)
			}
		}
		maps.Copy(files, library)
		files["ranker/legacy.go"] = []byte(`package ranker
 import "context"
 func(m *Model) Run(ctx context.Context,s *Scratch,ids,mask []int64,n int)([]float32,error){
 return m.RunTokens(ctx,s,ids,mask,n)
 }`)
	}
	if err = tmpl.ExecuteTemplate(&plan, "typed", struct {
		*Encoder
		Output string
	}{enc, fieldNames(p.Outputs)[0]}); err != nil {
		return err
	}
	files["plan_gen.go"] = []byte(plan.String())
	if enc.Modern || enc.BERT {
		return nil
	}
	cmd := "rerank"
	if enc.Search {
		cmd = "search"
	}
	cli, err := sources.ReadFile("_runtime/main.go")
	if err != nil {
		return err
	}
	files["cmd/"+cmd+"/main.go"] = bytes.Replace(cli, []byte(`model "model"`), []byte(fmt.Sprintf("model %q", path)), 1)
	return nil
}
