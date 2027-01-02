import os
from pathlib import Path
import platform
import subprocess
import tempfile
import unittest

import numpy as np
import onnx
from onnx import helper as h
import onnxruntime as ort


@unittest.skipUnless(platform.machine() in ("arm64", "aarch64"), "compares arm64 kernels")
class TestArm64Order(unittest.TestCase):
    def test_bitwise(self):
        # ONNX Runtime selects separate SVE kernels for Softmax. test_tensor.py checks the order used here exactly.
        info = Path("/proc/cpuinfo")
        sve = info.exists() and "sve" in info.read_text().split()
        rng = np.random.default_rng(0)
        nodes, weights, inputs, outputs, values = [], [], [], [], []

        def case(op, x, *params, **attrs):
            i = len(values)
            names = [f"x{i}"]
            for j, param in enumerate(params):
                names.append(f"w{i}_{j}")
                weights.append(onnx.numpy_helper.from_array(param.astype(np.float32), names[-1]))
            values.append(x.astype(np.float32))
            inputs.append(h.make_tensor_value_info(names[0], 1, x.shape))
            outputs.append(h.make_tensor_value_info(f"y{i}", 1, x.shape))
            nodes.append(h.make_node(op, names, [f"y{i}"], **attrs))

        for width in (1, 3, 5, 17, 768, 4096):
            x = rng.normal(size=(3, width)) * 4 + 1
            scale, bias = rng.normal(size=(2, width))
            case("LayerNormalization", x, scale, axis=-1, epsilon=1e-5)
            case("LayerNormalization", x, scale, bias, axis=-1, epsilon=1e-5)
        # The scale and bias step needs a single rounding: 1.5 * (1 + 2**-23) - 2**-60.
        scale, bias = np.ones(6), np.zeros(6)
        scale[0], bias[0] = 1 + 2**-23, -2.0**-60
        case("LayerNormalization", np.array([[3, -3, 0, 0, 0, 0]]), scale, bias, axis=-1, epsilon=1.0)
        case("LayerNormalization", np.array([[7.0] * 6, [-0.0] * 6]), scale, axis=-1, epsilon=1e-5)
        case("Softmax", np.array([[0, -86.9, -87]]), axis=-1)
        case("Softmax", np.array([[-0.0], [5]]), axis=-1)
        for width in (1, 3, 4, 5, 7, 8, 16, 20, 31, 128, 300, 4096):
            case("Softmax", rng.normal(size=(5, width)) * 4, axis=-1)
        angles = np.concatenate([np.linspace(-8192, 8192, 4097), rng.normal(size=4096) * 4, [0, -0.0]])
        case("Sin", angles)
        case("Cos", angles)
        model = h.make_model(h.make_graph(nodes, "order", inputs, outputs, weights),
                             opset_imports=[h.make_opsetid("", 17)], ir_version=8)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
        expected = session.run(None, {f"x{i}": x for i, x in enumerate(values)})
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            onnx.save(model, root / "test.onnx")
            subprocess.run(["go", "run", "./cmd/onnx2go", "generate", root / "test.onnx", "--aot",
                            "--output", root / "net"], check=True, cwd=Path(__file__).resolve().parents[1])
            np.concatenate([x.ravel() for x in values]).tofile(root / "net/input.bin")
            (root / "net/order_test.go").write_text('''package net
import("bytes";"context";"encoding/binary";"os";"testing")
func TestRecovery(t *testing.T){
 x:=Tensor{[]int{1,4},[]float32{3e38,-3e38,3e38,-3e38}}
 y:=layerNormalization(x,Tensor{[]int{4},[]float32{1,1,1,1}},Tensor{},-1,1e-5)
 for i,v:=range y.Data{if v!=float32(1-2*(i%2)){t.Fatal(i,v)}}
}
func TestLostVariance(t *testing.T){
 y:=layerNormalization(Tensor{[]int{1,2},[]float32{16777218,16777216}},Tensor{[]int{2},[]float32{1,1}},Tensor{},-1,1e-5)
 if y.Data[0]<1||y.Data[0]>2{t.Fatal(y.Data)}
}
func TestOrder(t *testing.T){
 p,err:=Load("weights.bin");if err!=nil{t.Fatal(err)}
 f,err:=os.Open("input.bin");if err!=nil{t.Fatal(err)}
 read:=func(shape ...int)Tensor{x:=allocate[float32](shape);if err:=binary.Read(f,binary.LittleEndian,x.Data);err!=nil{t.Fatal(err)};return x}
 out,err:=p.Run(context.Background(),Input{''' + ",".join(
                f"read({','.join(map(str, x.shape))})" for x in values) + '''})
 if err!=nil{t.Fatal(err)}
 var b bytes.Buffer
 for _,y:=range []Tensor{''' + ",".join(f"out.Y{i}" for i in range(len(values))) + '''}{binary.Write(&b,binary.LittleEndian,y.Data)}
 if err:=os.WriteFile("output.bin",b.Bytes(),0o600);err!=nil{t.Fatal(err)}
}''')
            for experiment in ("", "simd"):
                subprocess.run(["go", "test", "-count=1", "."], cwd=root / "net", check=True,
                               env=dict(os.environ, GOWORK="off", GOFLAGS="-buildvcs=false",
                                        CGO_ENABLED="0", GOEXPERIMENT=experiment))
                actual, start = np.fromfile(root / "net/output.bin", np.uint32), 0
                for node, y in zip(nodes, expected, strict=True):
                    with self.subTest(op=node.op_type, shape=y.shape, inputs=len(node.input), experiment=experiment):
                        bits = actual[start:start + y.size]
                        if node.op_type == "Softmax" and sve:
                            np.testing.assert_allclose(bits.view(np.float32), y.ravel(), rtol=1e-5, atol=1e-6)
                        else:
                            np.testing.assert_array_equal(bits, y.ravel().view(np.uint32))
                    start += y.size


if __name__ == "__main__":
    unittest.main()
