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

type Pool struct {
	model *Model
	tok   *Tokenizer
	free  chan *Scratch
}

func NewPool(model *Model, tok *Tokenizer, workers int) (*Pool, error) {
	if model == nil || tok == nil || workers < 1 {
		return nil, errors.New("expected a model, tokenizer and positive worker count")
	}
	p := &Pool{model: model, tok: tok, free: make(chan *Scratch, workers)}
	for range workers {
		p.free <- &Scratch{slots: workers}
	}
	return p, nil
}

func (p *Pool) Predict(ctx context.Context, q Request) (Response, error) {
	select {
	case <-ctx.Done():
		return Response{}, ctx.Err()
	case s := <-p.free:
		defer func() { p.free <- s }()
		if err := ctx.Err(); err != nil {
			return Response{}, err
		}
		return predict(ctx, p.model, p.tok, s, q)
	}
}

func predict(ctx context.Context, model *Model, tok *Tokenizer, scratch *Scratch, q Request) (Response, error) {
	if len(q.Docs) == 0 || len(q.Docs) > 10 {
		return Response{}, errors.New("expected 1 to 10 documents")
	}
	ids, mask, n := tok.batch(ctx, q)
	if n == 0 {
		if err := ctx.Err(); err != nil {
			return Response{}, err
		}
		return Response{}, context.DeadlineExceeded
	}
	v, err := model.Run(ctx, scratch, ids, mask, n)
	if err != nil {
		return Response{}, err
	}
	return finish(v), nil
}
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
