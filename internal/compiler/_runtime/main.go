//go:build goexperiment.simd && (amd64.v3 || arm64)

package main

import (
	"context"
	"encoding/json/v2"
	"errors"
	"flag"
	"fmt"
	model "model"
	"os"
)

func run() error {
	vocab := flag.String("tokenizer", "", "tokenizer JSON file")
	weights := flag.String("weights", "", "generated weight file")
	flag.Parse()
	if *vocab == "" || *weights == "" || flag.NArg() != 0 {
		return errors.New("provide -tokenizer and -weights")
	}
	var q model.Request
	if err := json.UnmarshalRead(os.Stdin, &q); err != nil {
		return err
	}
	tok, err := model.TokenizerFrom(*vocab)
	if err != nil {
		return err
	}
	m, err := model.Load(*weights)
	if err != nil {
		return err
	}
	pool, err := model.NewPool(m, tok, 1)
	if err != nil {
		return err
	}
	result, err := pool.Predict(context.Background(), q)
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
