package compiler

import (
	"bytes"
	"crypto/sha256"
	"embed"
	"encoding/binary"
	"errors"
	"fmt"
	"go/format"
	"go/token"
	"io"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"golang.org/x/mod/modfile"
	"golang.org/x/mod/module"
)

//go:embed _runtime/*.go _runtime/LICENSE-onnxruntime matrix/run.go
var sources embed.FS

func Generate(raw []byte, dir string) error {
	return GeneratePackage(raw, dir, nil)
}

func importPath(dir string) (string, string, error) {
	dest, err := filepath.Abs(dir)
	if err != nil {
		return "", "", err
	}
	for parent := filepath.Dir(dest); ; parent = filepath.Dir(parent) {
		data, err := os.ReadFile(filepath.Join(parent, "go.mod"))
		if err == nil {
			rel, err := filepath.Rel(parent, dest)
			if err != nil {
				return "", "", err
			}
			rel = filepath.ToSlash(rel)
			if strings.Contains("/"+rel, "/vendor/") {
				return "", "", fmt.Errorf("cannot import %q: choose an output outside vendor", rel)
			}
			path := modfile.ModulePath(data) + "/" + rel
			if err := module.CheckImportPath(path); err != nil {
				return "", "", err
			}
			return path, parent, nil
		}
		if !os.IsNotExist(err) {
			return "", "", err
		}
		if filepath.Dir(parent) == parent {
			return "model", "", nil
		}
	}
}

func GeneratePackage(raw []byte, dir string, override *string) error {
	return GeneratePackageWithHints(raw, dir, override, io.Discard)
}

type modelRequirements struct {
	name, checksum               string
	goMLX, directText, localText bool
}

func (p *Plan) modelRequirements() modelRequirements {
	if p.StaticEmbedding != nil {
		return modelRequirements{name: "StaticEmbedding", checksum: "5885cfbc1978437bf77e3e24f85376dd0c9c283ec8cd49f862d816341cc53604", goMLX: true, localText: true}
	}
	enc := p.Encoder
	if enc != nil && enc.Modern {
		return modelRequirements{name: "ModernBERT", checksum: "0f6e8bf251fbf4109d3ba351cefd30b5ea7477f47cd18c1196528dd19fa2b674", goMLX: true, localText: true}
	}
	if enc != nil && enc.Search && p.Constants[enc.Fields[0]].Dims[0] == 30522 {
		return modelRequirements{name: "BGE", checksum: "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35", goMLX: true, directText: true}
	}
	return modelRequirements{}
}

func (r modelRequirements) verify(raw []byte) error {
	if r.checksum != "" && fmt.Sprintf("%x", sha256.Sum256(raw)) != r.checksum {
		return fmt.Errorf("unsupported %s model checksum", r.name)
	}
	return nil
}

func GeneratePackageWithHints(raw []byte, dir string, override *string, hints io.Writer) error {
	return generatePackage(raw, dir, override, hints, false)
}

func GenerateBERT(raw []byte, dir string, override *string) error {
	return generatePackage(raw, dir, override, io.Discard, true)
}

func generatePackage(raw []byte, dir string, override *string, hints io.Writer, bert bool) error {
	pkg, err := packageName(dir, override)
	if err != nil {
		return err
	}
	path, root, err := importPath(dir)
	if err != nil {
		return err
	}
	m, err := Decode(raw)
	if err != nil {
		return err
	}
	p, err := analyze(m, bert)
	if err != nil {
		return err
	}
	if bert {
		return generatePlan(p, dir, pkg, path, false)
	}
	req := p.modelRequirements()
	if err := req.verify(raw); err != nil {
		return err
	}
	var hint string
	if req.goMLX {
		if root == "" {
			return fmt.Errorf("%s requires a Go module: run go mod init example.org/app in the intended module root, then generate inside it", req.name)
		}
		dest, err := filepath.Abs(dir)
		if err != nil {
			return err
		}
		if dest == filepath.Join(root, "vendor") {
			return fmt.Errorf("choose a %s output directory outside vendor", req.name)
		}
		if _, err := os.Stat(filepath.Join(root, "vendor")); err == nil {
			return fmt.Errorf("move vendor outside the module, generate %s and install dependencies, then run go mod vendor from the module root", req.name)
		} else if !os.IsNotExist(err) {
			return err
		}
		data, err := os.ReadFile(filepath.Join(root, "go.mod"))
		if err != nil {
			return err
		}
		f, err := modfile.Parse("go.mod", data, nil)
		if err != nil {
			return err
		}
		hint = req.hint(f)
		if p.Encoder != nil && p.Encoder.Search {
			p.Encoder.BGE = true
		}
	}
	if err := generatePlan(p, dir, pkg, path, root == ""); err != nil {
		return err
	}
	if hint != "" && hints != nil {
		fmt.Fprintln(hints, hint)
	}
	return nil
}

func generatePlan(p *Plan, dir, pkg, path string, standalone bool) error {
	var err error
	files := map[string][]byte{}
	if standalone {
		files["go.mod"] = []byte("module model\n\ngo 1.27.0\n")
	}
	if p.StaticEmbedding != nil {
		err = staticFiles(files, p)
	} else if p.Encoder == nil {
		err = matrixFiles(files, p)
	} else {
		err = encoderFiles(files, p, path)
	}
	if err != nil {
		return err
	}
	for name, data := range files {
		if strings.HasSuffix(name, ".go") {
			if !strings.Contains(name, "/") {
				old := "package model"
				if p.Encoder != nil {
					old = "package main"
				}
				data = bytes.Replace(data, []byte(old), []byte("package "+pkg), 1)
			}
			files[name], err = format.Source(data)
			if err != nil {
				return fmt.Errorf("%s: %w", name, err)
			}
		}
	}
	return publish(dir, files)
}

func publish(dir string, files map[string][]byte) (err error) {
	dir = filepath.Clean(dir)
	if _, err := os.Lstat(dir); err == nil {
		return fmt.Errorf("%s: %w", dir, os.ErrExist)
	} else if !os.IsNotExist(err) {
		return err
	}
	parent := filepath.Dir(dir)
	if err := os.MkdirAll(parent, 0755); err != nil {
		return err
	}
	stage, err := os.MkdirTemp(parent, ".generate-*")
	if err != nil {
		return err
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, os.RemoveAll(stage))
		}
	}()
	for name, data := range files {
		path := filepath.Join(stage, name)
		if err = os.MkdirAll(filepath.Dir(path), 0755); err != nil {
			return err
		}
		if err = os.WriteFile(path, data, 0600); err != nil {
			return err
		}
	}
	return os.Rename(stage, dir)
}

func matrixFiles(files map[string][]byte, p *Plan) error {
	prog, err := Lower(p, true)
	if err != nil {
		return err
	}
	run, err := sources.ReadFile("matrix/run.go")
	if err != nil {
		return err
	}
	files["run.go"] = bytes.Replace(run, []byte("package matrix"), []byte("package model"), 1)
	var code strings.Builder
	var data []byte
	fmt.Fprintf(&code, `package model
import("context";"os";"crypto/sha256";"fmt";"math";"encoding/binary")
func Load(path string)(Program,error){
 raw,e:=os.ReadFile(path);if e!=nil{return Program{},e}
 if fmt.Sprintf("%%x",sha256.Sum256(raw))!=checksum{return Program{},fmt.Errorf("weight checksum")}
 w:=make([]float32,len(raw)/4)
 for i:=range w{w[i]=math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))}
 return Program{Inputs:%#v,Optional:%#v,Outputs:%#v,Slots:%d,Constants:map[string]Tensor{
`, prog.Inputs, prog.Optional, prog.Outputs, prog.Slots)
	for _, k := range slices.Sorted(maps.Keys(prog.Constants)) {
		t := prog.Constants[k]
		start := len(data) / 4
		for _, v := range t.Data {
			data = binary.LittleEndian.AppendUint32(data, math.Float32bits(v))
		}
		fmt.Fprintf(&code, "%q:{%d,%d,w[%d:%d]},\n", k, t.Rows, t.Cols, start, len(data)/4)
	}
	code.WriteString("},Steps:[]Step{\n")
	for _, s := range prog.Steps {
		fmt.Fprintf(&code, "{%q,%q,%q,%q,%t,%d},\n", s.Op, s.A, s.B, s.Out, s.Relu, s.Slot)
	}
	fmt.Fprintf(&code, "}},nil}\nconst checksum=\"%x\"\n", sha256.Sum256(data))
	matrixAPI(&code, p)
	files["weights.bin"] = data
	files["model.go"] = []byte(code.String())
	return nil
}

func packageName(dir string, override *string) (string, error) {
	pkg := filepath.Base(filepath.Clean(dir))
	if override != nil {
		pkg = *override
	}
	if !token.IsIdentifier(pkg) || pkg == "_" || pkg == "main" || pkg == "documentation" {
		return "", fmt.Errorf("invalid library package %q: use --package with a valid Go package name", pkg)
	}
	return pkg, nil
}
