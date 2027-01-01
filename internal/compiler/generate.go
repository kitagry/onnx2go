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
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"golang.org/x/mod/modfile"
	"golang.org/x/mod/module"
)

//go:embed _runtime/*.go matrix/run.go
var sources embed.FS

func Generate(raw []byte, dir string) error {
	return GeneratePackage(raw, dir, nil)
}

func importPath(dir string) (string, bool, error) {
	dest, err := filepath.Abs(dir)
	if err != nil {
		return "", false, err
	}
	for parent := filepath.Dir(dest); ; parent = filepath.Dir(parent) {
		data, err := os.ReadFile(filepath.Join(parent, "go.mod"))
		if err == nil {
			rel, err := filepath.Rel(parent, dest)
			if err != nil {
				return "", false, err
			}
			rel = filepath.ToSlash(rel)
			if strings.Contains("/"+rel, "/vendor/") {
				return "", false, fmt.Errorf("cannot import %q: choose an output outside vendor", rel)
			}
			path := modfile.ModulePath(data) + "/" + rel
			if err := module.CheckImportPath(path); err != nil {
				return "", false, err
			}
			return path, false, nil
		}
		if !os.IsNotExist(err) {
			return "", false, err
		}
		if filepath.Dir(parent) == parent {
			return "model", true, nil
		}
	}
}

func GeneratePackage(raw []byte, dir string, override *string) error {
	pkg := filepath.Base(filepath.Clean(dir))
	if override != nil {
		pkg = *override
	}
	if !token.IsIdentifier(pkg) || pkg == "_" || pkg == "main" || pkg == "documentation" {
		return fmt.Errorf("invalid library package %q: use --package with a valid Go package name", pkg)
	}
	path, standalone, err := importPath(dir)
	if err != nil {
		return err
	}
	m, err := Decode(raw)
	if err != nil {
		return err
	}
	p, err := Analyze(m)
	if err != nil {
		return err
	}
	return generatePlan(p, dir, pkg, path, standalone)
}

func generatePlan(p *Plan, dir, pkg, path string, standalone bool) error {
	var err error
	files := map[string][]byte{}
	if standalone {
		files["go.mod"] = []byte("module model\n\ngo 1.27.0\n")
	}
	if p.Encoder == nil {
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
