package main

import (
	"flag"
	"fmt"
	"github.com/kitagry/onnx2go/internal/compiler"
	"io"
	"os"
)

func run(args []string) error {
	const usage = "usage: onnx2go generate model.onnx --output ./model [--package name] [--bert]"
	if len(args) < 2 || args[0] != "generate" {
		return fmt.Errorf("%s", usage)
	}
	fs := flag.NewFlagSet("generate", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	dir := fs.String("output", "", "")
	bert := fs.Bool("bert", false, "")
	var pkg *string
	fs.Func("package", "", func(name string) error { pkg = &name; return nil })
	if err := fs.Parse(args[2:]); err != nil {
		return fmt.Errorf("%w: %s", err, usage)
	}
	if fs.NArg() != 0 || *dir == "" {
		return fmt.Errorf("%s", usage)
	}
	raw, err := os.ReadFile(args[1])
	if err != nil {
		return err
	}
	if *bert {
		return compiler.GenerateBERT(raw, *dir, pkg)
	}
	return compiler.GeneratePackageWithHints(raw, *dir, pkg, os.Stderr)
}
func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
