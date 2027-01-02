import os
from pathlib import Path
import platform
import sys
import subprocess
import tempfile
import unittest

import onnx
from onnx import helper as h


class TestShortSoftmax(unittest.TestCase):
    def test_contiguous_exponents(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            net = root / "net"
            x, y = [h.make_tensor_value_info(k, 1, ["M", "N"]) for k in ("x", "y")]
            node = h.make_node("Softmax", ["x"], ["y"], axis=-1)
            model = h.make_model(h.make_graph([node], "rows", [x], [y]),
                                 opset_imports=[h.make_opsetid("", 18)], ir_version=9)
            onnx.save(model, root / "rows.onnx")
            (root / "go.mod").write_text("module example.org/client\n\ngo 1.27.0\n")
            subprocess.run(["go", "run", "./cmd/onnx2go", "generate", root / "rows.onnx",
                            "--aot", "--output", net], cwd=Path(__file__).resolve().parents[1],
                           check=True)
            source = net / "softmax_amd64.go"
            body = source.read_text()
            start = body.index("{", body.index("func softExp(")) + 1
            source.write_text(body[:start] + "\n batches++\n" + body[start:])
            (net / "rows_test.go").write_text(TEST)
            info = Path("/proc/cpuinfo")
            flags = set(info.read_text().split()) if info.exists() else set()
            for level, required in [
                ("v1", set()),
                ("v3", {"avx2", "fma", "bmi1", "bmi2", "f16c", "abm", "movbe", "xsave"}),
                ("v4", {"avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl"}),
            ]:
                with self.subTest(level=level):
                    env = dict(os.environ, GOWORK="off", CGO_ENABLED="0", GOAMD64=level,
                               GOOS="linux", GOARCH="amd64", GOEXPERIMENT="" if level == "v1" else "simd")
                    subprocess.run(["go", "test", "-c", "-o", "rows.test", "./net"],
                                   cwd=root, check=True, env=env)
                    if sys.platform == "linux" and platform.machine() == "x86_64" and required <= flags:
                        subprocess.run(["./rows.test"], cwd=root, check=True, env=env)


TEST = r'''package net

import (
    "context"
    "math"
    "os"
    "slices"
    "testing"
)

var batches int

func TestRows(t *testing.T) {
    values := []float32{0, -1, -87, math.Nextafter32(-87, 0), math.Nextafter32(-87, -88),
        -103, -104, -math.MaxFloat32, math.Float32frombits(1<<31)}
    for n := 15; n <= 32; n++ {
        for m := 1; m <= 35; m++ {
            x := allocate[float32]([]int{m, n})
            for i := range x.Data { x.Data[i] = values[i%len(values)] }
            x.Data[n-1] = math.MaxFloat32
            input := slices.Clone(x.Data)
            buf := make([]float32, m*n)
            for j := range buf { buf[j] = 42 }
            ws := workspace{free: map[int][][]float32{len(buf): {buf}}, retained:len(buf)}
            batches = 0
            y := softmax(x, -1, &ws)
            if len(buf) >= minBufferSize && &buf[0] != &y.Data[0] { t.Fatal("reuse") }
            if os.Getenv("GOAMD64") == "v4" {
                want := m*(n/16)*2
                if n >= 16 && n < 32 { want = m*n/8 }
                if batches != want { t.Fatal(m, n, batches, want) }
            }
            for i := 0; i < len(input); i += n {
                row := input[i:i+n]
                peak := slices.Max(row)
                var sums [16]float32
                ref := make([]float32, n)
                for j, a := range row {
                    ref[j] = exponential(a-peak, [4]float32{0x1.694p-10, 0x1.125edcp-7, 0x1.555b5ap-5, 0x1.555450p-3})
                    sums[j%16] += ref[j]
                }
                for j := range 8 { sums[j] += sums[j+8] }
                for stride := 1; stride < 8; stride *= 2 {
                    for j := 0; j < 8; j += 2*stride { sums[j] += sums[j+stride] }
                }
                for j, a := range ref {
                    if math.Float32bits(y.Data[i+j]) != math.Float32bits(a*(1/sums[0])) ||
                        math.Float32bits(x.Data[i+j]) != math.Float32bits(row[j]) {
                        t.Fatal(m, n, i, j)
                    }
                }
            }
        }
    }
}

func TestErrors(t *testing.T) {
    ctx, cancel := context.WithCancel(context.Background())
    cancel()
    for _, v := range []float32{float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1))} {
        x := Tensor{[]int{2,20}, make([]float32,40)}
        x.Data[37] = v
        if _, err := (Program{}).Run(ctx, Input{X:x}); err != context.Canceled { t.Fatal(err) }
        if _, err := (Program{}).Run(context.Background(), Input{X:x}); err == nil || err.Error() != "nonfinite value" {
            t.Fatal(err)
        }
    }
}
'''
