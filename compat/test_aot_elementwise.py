import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import onnx
from onnx import helper as h


ROOT = Path(__file__).resolve().parents[1]


class TestElementwise(unittest.TestCase):
    def test_run(self):
        data = h.make_tensor_value_info("x", 1, ["batch", "width"])
        outputs = [h.make_tensor_value_info(name, kind, ["batch", "width"])
                   for name, kind in (("y", 1), ("same", 9), ("integer", 7))]
        weights = [h.make_tensor(name, 1, [], [v])
                   for name, v in (("divisor", 2 ** 0.5), ("two", 2.0))]
        nodes = [h.make_node(op, args, [out]) for op, args, out in (
            ("Mul", ["x", "two"], "product"),
            ("Div", ["product", "divisor"], "ratio"),
            ("Erf", ["ratio"], "y"),
            ("Equal", ["y", "x"], "same"),
        )]
        nodes.append(h.make_node("Cast", ["y"], ["integer"], to=7))
        model = h.make_model(h.make_graph(nodes, "round", [data], outputs, weights),
                             opset_imports=[h.make_opsetid("", 18)], ir_version=9)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            onnx.save(model, root / "test.onnx")
            subprocess.run(["go", "run", "./cmd/onnx2go", "generate", root / "test.onnx",
                            "--aot", "--output", root / "net"], cwd=ROOT, check=True)
            net = root / "net"
            self.assertTrue((net / "LICENSE-onnxruntime").exists())
            self.assertFalse((net / "divForErf.go").exists())
            self.assertFalse((net / "add.go").exists())
            (net / "element_test.go").write_text(CHECK)
            subprocess.run(["go", "test", "."], cwd=net, check=True,
                           env=dict(os.environ, GOWORK="off", GOPROXY="off", GOFLAGS="-buildvcs=false"))


CHECK = r'''package net

import (
	"context"
	"math"
	"slices"
	"sync"
	"testing"
)

func TestRun(t *testing.T) {
	p, err := Load("weights.bin")
	if err != nil {
		t.Fatal(err)
	}
	x := Tensor{[]int{1, 529}, make([]float32, 529)}
	for i := range x.Data {
		x.Data[i] = float32(i-260) / 211
	}
	x.Data[0] = math.Float32frombits(1 << 31)
	old := slices.Clone(x.Data)
	product := mul(x, p.weights[1])
	want := erf(div(product, p.weights[0]))
	rec := erf(divForTest(product, p.weights[0].Data[0]))
	if slices.Equal(want.Data, rec.Data) {
		t.Fatal("no rounding witness")
	}
	eq := equal(want, x)
	ints := cast[int64](want)
	var wg sync.WaitGroup
	var outputs [8]Output
	for i := range outputs {
		wg.Go(func() {
			out, e := p.Run(context.Background(), Input{X: x})
			if e != nil || !slices.Equal(out.Integer.Data, ints.Data) || !slices.Equal(out.Same.Data, eq.Data) {
				t.Error(i, e)
				return
			}
			for j, v := range out.Y.Data {
				if math.Float32bits(v) != math.Float32bits(want.Data[j]) {
					t.Error(i, j)
					return
				}
			}
			outputs[i] = out
		})
	}
	wg.Wait()
	if t.Failed() {
		return
	}
	outputs[0].Y.Data[0] = 1
	if math.Float32bits(outputs[1].Y.Data[0]) != math.Float32bits(want.Data[0]) {
		t.Fatal("shared output")
	}
	for i, v := range x.Data {
		if math.Float32bits(v) != math.Float32bits(old[i]) {
			t.Fatal(i)
		}
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if _, err = p.Run(ctx, Input{X: x}); err != nil {
		t.Fatal(err)
	}
	x.Data[0] = math.MaxFloat32
	for _, c := range []context.Context{context.Background(), ctx} {
		if _, err = p.Run(c, Input{X: x}); err == nil || err.Error() != "nonfinite value" {
			t.Fatal(err)
		}
	}
	cancel()
	if _, err = p.Run(ctx, Input{X: x}); err != context.Canceled {
		t.Fatal(err)
	}
}

func divForTest(x Tensor, d float32) Tensor {
	y := allocate[float32](x.Shape)
	for i, v := range x.Data {
		y.Data[i] = v * (1 / d)
	}
	return y
}
'''
