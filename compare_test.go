//go:build comparison

package model

import (
	"bufio"
	"encoding/json/v2"
	"fmt"
	"os"
	"testing"
	"time"
)

func TestCompare(t *testing.T) {
	model, err := Load(os.Getenv("COMPARE_WEIGHTS"))
	if err != nil {
		t.Fatal(err)
	}
	tok, err := TokenizerFrom(os.Getenv("COMPARE_TOKENIZER"))
	if err != nil {
		t.Fatal(err)
	}
	in := bufio.NewReader(os.Stdin)
	line, err := in.ReadBytes('\n')
	if err != nil {
		t.Fatal(err)
	}
	var req Request
	if err = json.Unmarshal(line, &req); err != nil {
		t.Fatal(err)
	}
	ctx := t.Context()
	var scratch Scratch
	ids, mask, n := tok.batch(ctx, req)
	if err = json.MarshalWrite(os.Stdout, [][]int64{ids, mask}); err != nil {
		t.Fatal(err)
	}
	fmt.Println()
	sc := bufio.NewScanner(in)
	for sc.Scan() {
		start := time.Now()
		v, err := model.RunTokens(ctx, &scratch, ids, mask, n)
		core := time.Since(start)
		if err != nil {
			t.Fatal(err)
		}
		start = time.Now()
		result, err := predict(ctx, model, tok, &scratch, req)
		full := time.Since(start)
		if err != nil {
			t.Fatal(err)
		}
		if err = json.MarshalWrite(os.Stdout, []any{core.Nanoseconds(), full.Nanoseconds(), finish(v), result}); err != nil {
			t.Fatal(err)
		}
		fmt.Println()
	}
	if err = sc.Err(); err != nil {
		t.Fatal(err)
	}
}
