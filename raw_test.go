//go:build integration && goexperiment.simd && (amd64.v3 || arm64)

package model

import (
	"context"
	"encoding/json/v2"
	"math"
	"os"
	"os/exec"
	"slices"
	"testing"
)

func checkRaw(t *testing.T, m *Model, in Input, output func(Output) Tensor[float32], shape []int, prefix string) {
	t.Helper()
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := m.Run(ctx, in); err != context.Canceled {
		t.Fatal(err)
	}
	if _, err := m.Run(t.Context(), Input{}); err == nil {
		t.Fatal("missing inputs")
	}
	bad := in
	bad.AttentionMask.Shape = []int{1, 6}
	if _, err := m.Run(t.Context(), bad); err == nil {
		t.Fatal("mismatched shape")
	}
	out, err := m.Run(t.Context(), in)
	if err != nil {
		t.Fatal(err)
	}
	got := output(out)
	if !slices.Equal(got.Shape, shape) {
		t.Fatal(got.Shape)
	}
	if os.Getenv("REFERENCE") != "1" {
		return
	}
	cmd := exec.Command("python3", "-c", `
from reference import make_session, np
import sys,json
prefix=sys.argv[1]
feed={"input_ids":np.array([[1,2,3],[1,2,0]],dtype=np.int64),
      "attention_mask":np.array([[1,1,1],[1,1,0]],dtype=np.int64)}
if prefix:
    feed["token_type_ids"]=np.array([[0,1,0],[1,0,0]],dtype=np.int64)
print(json.dumps(make_session(prefix,1).run(None,feed)[0].flatten().tolist()))
`, prefix)
	cmd.Stderr = os.Stderr
	data, err := cmd.Output()
	if err != nil {
		t.Fatal(err)
	}
	var want []float32
	if err := json.Unmarshal(data, &want); err != nil || len(want) != len(got.Data) {
		t.Fatal(len(want), len(got.Data), err)
	}
	for i, x := range want {
		if !(math.Abs(float64(x-got.Data[i])) <= 1e-5+1e-4*math.Abs(float64(x))) {
			t.Fatalf("element %d: %g vs %g", i, got.Data[i], x)
		}
	}
}

func tokens(data ...int64) Tensor[int64] { return Tensor[int64]{Shape: []int{2, 3}, Data: data} }
