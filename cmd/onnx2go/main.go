package main

import (
	"fmt"
	"onnx2go/internal/compiler"
	"os"
)

func run(args []string) error {
	if len(args) != 4 || args[0] != "generate" || args[2] != "--output" || args[3] == "" {
		return fmt.Errorf("usage: onnx2go generate model.onnx --output ./model")
	}
	raw, err := os.ReadFile(args[1])
	if err != nil {
		return err
	}
	return compiler.Generate(raw, args[3])
}
func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
