import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import onnx
from onnx import helper as h
import onnxruntime as ort

from compat import test_aot_reduce_sum as reductions

value = reductions.value
node = h.make_node


class TestPositions(unittest.TestCase):
    setUpClass = classmethod(reductions.TestReduceSum.setUpClass.__func__)
    generate = reductions.TestReduceSum.generate
    compare = reductions.TestReduceSum.compare

    def test_positions(self):
        nodes = [node("Equal", ["mask", "one"], ["valid"]),
                 node("NonZero", ["valid"], ["z"]),
                 node("Transpose", ["z"], ["indices"], perm=[1, 0]),
                 node("GatherND", ["x", "indices"], ["y"])]
        inputs = [value(k, ["b", "s"]) for k in ["x", "mask"]]
        outputs = [value("z", [2, "n"]), value("indices", ["n", 2]), value("y", ["n"])]
        graph = h.make_graph(nodes, "positions", inputs, outputs, [h.make_tensor("one", 7, [], [1])])
        model = h.make_model(graph, opset_imports=[h.make_opsetid("", 14)], ir_version=9)
        onnx.checker.check_model(model)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "go.mod").write_text("module example.org/probe\n\ngo 1.27.0\n")
        onnx.save(model, root / "input.onnx")
        subprocess.run([self.cli, "generate", "input.onnx", "--aot", "--output", "model"], cwd=root, check=True)
        (root / "main.go").write_bytes((reductions.ROOT / "compat/main.go.txt").read_bytes())
        session = ort.InferenceSession(str(root / "input.onnx"), providers=["CPUExecutionProvider"])
        for mask in [[[1, 0, 1, 0], [0]*4, [1, 1, 0, 1]], [[1, 1, 1], [1, 1, 1]], [[2, 0, 1]]]:
            mask = np.asarray(mask, dtype=np.int64)
            x = np.arange(mask.size, dtype=np.int64).reshape(mask.shape)
            data = json.dumps([dict(Shape=v.shape, Data=v.flatten().tolist()) for v in [x, mask]])
            result = subprocess.run(["go", "run", ".", "model/weights.bin"], cwd=root,
                                    input=data, capture_output=True, text=True, check=True)
            expected = session.run(None, dict(x=x, mask=mask))
            for actual, ref in zip(json.loads(result.stdout), expected, strict=True):
                self.assertEqual(tuple(actual["Shape"]), ref.shape)
                self.assertEqual(actual["Data"], ref.flatten().tolist())
        (root / "model" / "positions_test.go").write_text('''package model
import ("slices"; "testing"; "strings")
func TestRetain(t *testing.T) {
 p,err:=Load("weights.bin");if err!=nil{t.Fatal(err)}
 x:=IntTensor{[]int{2,2},[]int64{5,6,7,8}}
 mask:=IntTensor{[]int{2,2},[]int64{0,1,0,0}}
 run:=func()(Output,error){return p.Run(t.Context(),Input{X:x,Mask:mask})}
 out,err:=run();if err!=nil{t.Fatal(err)}
 if !slices.Equal(mask.Data,[]int64{0,1,0,0}) || !slices.Equal(x.Data,[]int64{5,6,7,8}) {t.Fatal("input changed")}
 mask.Data[1]=0
 if _,err:=run();err==nil || !strings.Contains(err.Error(),"NonZero"){t.Fatal(err)}
 mask.Data[2]=1
 next,err:=run();if err!=nil{t.Fatal(err)}
 if !slices.Equal(next.Y.Data,[]int64{7}) || !slices.Equal(out.Y.Data,[]int64{6}) ||
    !slices.Equal(out.Z.Data,[]int64{0,1}) || !slices.Equal(out.Indices.Data,[]int64{0,1}) {t.Fatal("output changed")}
}
''')
        subprocess.run(["go", "test", "./model"], cwd=root, check=True)

    def test_gather(self):
        x = [[10, 11, 12], [20, 21, 22]]
        inputs = [value("x", [2, 3]), value("i", ["n", "width"])]
        root = self.generate(inputs, [node("GatherND", ["x", "i"], ["y"], batch_dims=0)], ["n"])
        self.compare(root, x, [[-2, -3], [0, 2], [-1, -1], [0, 2]])
        for ids in [[2, 0], [-3, 1], [0, 3], [1, -4], [0, -(2**63)], [2**63-1, 0], [1], [0, 1, 2]]:
            self.compare(root, x, [ids], reject="GatherND")

    def test_dynamic(self):
        for x, i in [([1], [[0, 0]]), ([[1]], [0, 0]), ([[1]], [[0]])]:
            inputs = [value("u", np.shape(x)), value("v", np.shape(i))]
            nodes = [node("Cast", ["u"], ["x"], to=7), node("Cast", ["v"], ["i"], to=7),
                     node("GatherND", ["x", "i"], ["y"])]
            self.compare(self.generate(inputs, nodes, [1]), x, i, reject="GatherND")
        nodes = [node("Cast", ["u"], ["x"], to=9), node("NonZero", ["x"], ["y"])]
        self.compare(self.generate([value("u", [1])], nodes, [2, 1]), [1], reject="NonZero")

    def test_invalid(self):
        x, i = value("x", [2, 3]), value("i", [1, 2])
        b = value("mask", [2, 3], 9)
        for op, inputs, attrs in [
            ("NonZero", [], {}), ("NonZero", [x], {}), ("NonZero", [b, x], {}),
            ("NonZero", [value("b", [3], 9)], {}), ("NonZero", [b], {"axis": 0}),
            ("GatherND", [x], {}), ("GatherND", [x, i, b], {}), ("GatherND", [b, i], {}),
            ("GatherND", [x, b], {}), ("GatherND", [value("v", [3]), i], {}),
            ("GatherND", [x, value("j", [2])], {}), ("GatherND", [x, value("j", [2, 1])], {}),
            ("GatherND", [x, i], {"batch_dims": 1}), ("GatherND", [x, i], {"batch_dims": 0.0}),
        ]:
            self.generate(inputs, [node(op, [v.name for v in inputs], ["y"], **attrs)], [1], reject=op)
        for version in [11, 17, 18]:
            for op, inputs in [("NonZero", [b]), ("GatherND", [x, i])]:
                self.generate(inputs, [node(op, [v.name for v in inputs], ["y"])], [1], version, reject=op)

    def test_shape_is_vector(self):
        for args in [["s", "i"], ["i", "s"]]:
            nodes = [node("Cast", ["x"], ["v"], to=7), node("Shape", ["v"], ["s"]),
                     node("GatherND", args, ["y"])]
            self.generate([value("x", [2, 3]), value("i", [1, 2])], nodes, [1], reject="GatherND")
