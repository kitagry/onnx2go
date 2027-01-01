package main

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"os"
)

func tokenizerData(path string) ([]byte, error) {
	data, e := os.ReadFile(path)
	if e != nil {
		return nil, e
	}
	if fmt.Sprintf("%x", sha256.Sum256(data)) != tokenizerHash {
		return nil, errors.New("unsupported tokenizer")
	}
	return data, nil
}
