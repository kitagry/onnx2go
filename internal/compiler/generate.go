package compiler

import (
	"bytes"
	"crypto/sha256"
	"embed"
	"encoding/binary"
	"errors"
	"fmt"
	"go/format"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

//go:embed _runtime/*.go matrix/run.go
var sources embed.FS

func Generate(raw []byte, dir string) error {
	m, err := Decode(raw)
	if err != nil {
		return err
	}
	p, err := Analyze(m)
	if err != nil {
		return err
	}
	files := map[string][]byte{"go.mod": []byte("module model\n\ngo 1.27.0\n")}
	if p.Encoder == nil {
		err = matrixFiles(files, p)
	} else {
		err = encoderFiles(files, p)
	}
	if err != nil {
		return err
	}
	for name, data := range files {
		if strings.HasSuffix(name, ".go") {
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
import("os";"crypto/sha256";"fmt";"math";"encoding/binary")
func Load(path string)(Program,error){
 raw,e:=os.ReadFile(path);if e!=nil{return Program{},e}
 if fmt.Sprintf("%%x",sha256.Sum256(raw))!=checksum{return Program{},fmt.Errorf("weight checksum")}
 w:=make([]float32,len(raw)/4)
 for i:=range w{w[i]=math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))}
 return Program{Inputs:%#v,Outputs:%#v,Slots:%d,Constants:map[string]Tensor{
`, prog.Inputs, prog.Outputs, prog.Slots)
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
	files["weights.bin"] = data
	files["model.go"] = []byte(code.String())
	return nil
}
