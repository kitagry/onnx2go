import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import onnx
from onnx import helper as h
import onnxruntime as ort


ROOT = Path(__file__).resolve().parents[1]


def tensor_graph():
    nodes = []
    outputs = []

    def op(name, args, out, **attrs):
        names = out.split()
        nodes.append(h.make_node(name, args.split(), names, **attrs))
        outputs.extend(names)

    def const(name, values):
        op("Constant", "", name, value=onnx.numpy_helper.from_array(np.asarray(values)))

    const("zero", 0)
    const("one", 1)
    const("two", 2)
    const("axes", [0])
    const("ends", [2])
    const("starts", [1])
    const("sizes", [1, 2])
    const("scale", np.array([1, 2, 1], np.float32))
    const("bias", np.array([0, 1, 2], np.float32))
    op("Shape", "ids", "dims")
    op("Gather", "dims zero", "batch", axis=0)
    op("Range", "zero batch one", "span")
    op("Unsqueeze", "span axes", "row")
    op("Squeeze", "row axes", "back")
    op("ConstantOfShape", "dims", "ones", value=h.make_tensor("", 7, [1], [1]))
    op("Sub", "ids ones", "diff")
    op("Abs", "diff", "absolute")
    op("LessOrEqual", "absolute one", "small")
    op("Not", "small", "large")
    op("Equal", "ids zero", "equal")
    op("Where", "large ids ones", "chosen")
    op("Expand", "one dims", "expanded")
    op("Cast", "chosen", "x", to=1)
    op("Mul", "x scale", "product")
    op("Div", "product scale", "quotient")
    op("Neg", "product", "negative")
    op("Add", "x bias", "shift")
    op("Sqrt", "shift", "root")
    op("Erf", "x", "erf")
    op("Cos", "x", "cos")
    op("Sin", "x", "sin")
    op("Transpose", "x", "transposed", perm=[1, 0])
    op("Concat", "x x", "joined", axis=-1)
    op("Split", "x sizes", "first second", axis=1)
    op("Slice", "x starts ends axes", "sliced")
    op("Reshape", "transposed dims", "restored", allowzero=0)
    op("Unsqueeze", "x axes", "left")
    op("MatMul", "left transposed", "matrix")
    op("Softmax", "matrix", "scores", axis=-1)
    op("LayerNormalization", "x scale bias", "normalized", axis=-1, epsilon=1e-5)
    x = h.make_tensor_value_info("ids", 7, ["B", 3])
    model = h.make_model(h.make_graph(nodes, "ops", [x], []), ir_version=9,
                         opset_imports=[h.make_opsetid("", 18)])
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True, data_prop=True)
    values = {v.name: v for v in inferred.graph.value_info}
    for name in outputs:
        model.graph.output.append(values[name])
    return model


class TestTensor(unittest.TestCase):
    def test_operators(self):
        model = tensor_graph()
        onnx.checker.check_model(model)
        x = np.array([[0, 1, 3], [1, 2, 5]], dtype=np.int64)
        session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
        expected = session.run(None, {"ids": x})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            onnx.save(model, root / "test.onnx")
            (root / "go.mod").write_text("module example.org/client\n\ngo 1.27.0\n")
            subprocess.run(["go", "run", "./cmd/onnx2go", "generate", root / "test.onnx",
                            "--aot", "--output", root / "net"], cwd=ROOT, check=True)
            code = '''package main
import ("context";"encoding/binary";"os";"example.org/client/net")
func write(x any){if err:=binary.Write(os.Stdout,binary.LittleEndian,x);err!=nil{panic(err)}}
func main(){
 p,err:=net.Load("net/weights.bin");if err!=nil{panic(err)}
 out,err:=p.Run(context.Background(),net.Input{Ids:net.IntTensor{Shape:[]int{2,3},Data:[]int64{0,1,3,1,2,5}}})
 if err!=nil{panic(err)}
'''
            for v in model.graph.output:
                field = v.name.capitalize()
                code += f"for _,d:=range out.{field}.Shape{{write(int64(d))}};write(out.{field}.Data)\n"
            (root / "main.go").write_text(code + "}\n")
            result = subprocess.check_output(["go", "run", "."], cwd=root, env=dict(
                os.environ, GOWORK="off", GOPROXY="off", CGO_ENABLED="0", GOFLAGS="-buildvcs=false"))
            for v, ref in zip(model.graph.output, expected, strict=True):
                with self.subTest(output=v.name):
                    shape = np.frombuffer(result, "<i8", count=ref.ndim)
                    np.testing.assert_array_equal(shape, ref.shape)
                    result = result[shape.nbytes:]
                    data = np.frombuffer(result, ref.dtype, count=ref.size)
                    np.testing.assert_allclose(data, ref.ravel(), rtol=1e-5, atol=1e-6)
                    result = result[data.nbytes:]
            self.assertFalse(result)

    def test_unary_boundaries(self):
        values = np.array([0, 0.921875, 0.921876, 3.925, 4, np.pi/2, 8191, 8192,
                           8193, 1e6, 1e20, np.finfo(np.float32).max], dtype="<f4")
        x = np.stack([values, -values])
        for name in ("Sin", "Cos", "Erf", "Softmax"):
            with self.subTest(op=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                net = root / "net"
                inp, out = [h.make_tensor_value_info(k, 1, x.shape) for k in ("x", "y")]
                node = h.make_node(name, ["x"], ["y"])
                model = h.make_model(h.make_graph([node], "op", [inp], [out]),
                                     opset_imports=[h.make_opsetid("", 18)], ir_version=9)
                session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
                ref, = session.run(None, {"x": x})
                onnx.save(model, root / "test.onnx")
                (root / "go.mod").write_text("module example.org/client\n\ngo 1.27.0\n")
                subprocess.run(["go", "run", "./cmd/onnx2go", "generate", root / "test.onnx",
                                "--aot", "--output", net], cwd=ROOT, check=True)
                (root / "main.go").write_text('''package main
import ("context";"encoding/binary";"os";"example.org/client/net")
func main(){
 data:=make([]float32,24)
 if err:=binary.Read(os.Stdin,binary.LittleEndian,data);err!=nil{panic(err)}
 p,err:=net.Load("net/weights.bin");if err!=nil{panic(err)}
 out,err:=p.Run(context.Background(),net.Input{X:net.Tensor{Shape:[]int{2,12},Data:data}})
 if err!=nil{panic(err)}
 if err:=binary.Write(os.Stdout,binary.LittleEndian,out.Y.Data);err!=nil{panic(err)}
}''')
                result = subprocess.check_output(["go", "run", "."], cwd=root, input=x.tobytes(),
                                                 env=dict(os.environ, GOFLAGS="-buildvcs=false", GOWORK="off"))
                got = np.frombuffer(result, "<f4").reshape(x.shape)
                self.assertTrue(np.isfinite(got).all() and np.isfinite(ref).all())
                np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)
                license_file = net / "LICENSE-onnxruntime"
                if name in ("Erf", "Softmax"):
                    self.assertEqual(license_file.read_bytes(),
                                     (ROOT / "internal/compiler/_runtime/LICENSE-onnxruntime").read_bytes())
                    self.assertFalse((net / "rope.go").exists())
                else:
                    self.assertFalse(license_file.exists())
                    self.assertTrue((net / "rope.go").exists())
                for other in ("Sin", "Cos", "Erf", "Softmax"):
                    self.assertEqual((net / (other.lower() + ".go")).exists(), name == other)
