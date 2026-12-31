//go:build goexperiment.simd && amd64.v3

package main

import (
	"context"
	"encoding/json/v2"
	"errors"
	"flag"
	"fmt"
	"os"
)

func run() error {
	vocab := flag.String("tokenizer", "", "tokenizer JSON file")
	weights := flag.String("weights", "", "generated weight file")
	flag.Parse()
	if *vocab == "" || *weights == "" || flag.NArg() != 0 {
		return errors.New("provide -tokenizer and -weights")
	}
	var q Request
	if err := json.UnmarshalRead(os.Stdin, &q); err != nil {
		return err
	}
	tok, err := TokenizerFrom(*vocab)
	if err != nil {
		return err
	}
	model, err := Load(*weights)
	if err != nil {
		return err
	}
	result, err := predict(context.Background(), model, tok, new(Scratch), q)
	if err != nil {
		return err
	}
	return json.MarshalWrite(os.Stdout, result)
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
