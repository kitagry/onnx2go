package compiler

import (
	"crypto/sha256"
	"fmt"
	"strings"
)

func staticFiles(files map[string][]byte, p *Plan) error {
	for _, name := range []string{"static", "batch", "tokenfile", "nfc"} {
		data, err := sources.ReadFile("_runtime/" + name + ".go")
		if err != nil {
			return err
		}
		_, body, _ := strings.Cut(string(data), "package main")
		files[name+".go"] = []byte("package model" + body)
	}
	data := p.StaticEmbedding.Raw
	if len(data) == 0 {
		return fmt.Errorf("expected raw static embedding weights")
	}
	files["weights.bin"] = data
	files["checksum.go"] = fmt.Appendf(nil, "package model\nconst checksum=\"%x\"\n", sha256.Sum256(data))
	return nil
}
