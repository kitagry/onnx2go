import json
import subprocess
import unittest

import numpy as np
from onnx import helper as h
import onnxruntime as ort

from compat import test_aot_fast_gelu as graphs


def value(name, shape):
    return h.make_tensor_value_info(name, 1, shape)


def mean(src="x", dst="y"):
    return h.make_node("ReduceMean", [src], [dst], axes=[0], keepdims=0)


class TestMeanRows(unittest.TestCase):
    setUpClass = classmethod(graphs.TestFastGelu.setUpClass.__func__)

    def build(self, inputs, nodes, outputs, reject=False, version=14):
        g = h.make_graph(nodes, "mean", inputs, outputs)
        root = graphs.TestFastGelu.generate(self, g, (("", version),), reject)
        if not reject:
            (root / "main.go").write_bytes((graphs.ROOT / "compat/main.go.txt").read_bytes())
        return root

    def run_model(self, root, *args, reject=False):
        data = json.dumps([dict(Shape=x.shape, Data=x.flatten().tolist()) for x in args])
        result = subprocess.run(["go", "run", ".", "model/weights.bin"], cwd=root,
                                input=data, capture_output=True, text=True)
        if reject:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("panic:", result.stderr)
            return result.stderr
        self.assertEqual(result.returncode, 0, result.stderr)
        return [np.asarray(x["Data"], dtype=np.float32).reshape(x["Shape"]) for x in json.loads(result.stdout)]

    def compare(self, root, x, *args):
        y, = self.run_model(root, x, *args)
        ref = np.zeros(x.shape[1], dtype=np.float32)
        for row in x if not args else x[args[0]]:
            ref += row
        ref /= np.float32(len(args[0]) if args else len(x))
        np.testing.assert_equal(y.view(np.uint32), ref.view(np.uint32))
        session = ort.InferenceSession(str(root / "input.onnx"), providers=["CPUExecutionProvider"])
        expected, = session.run(None, {v.name: a for v, a in zip(session.get_inputs(), (x, *args), strict=True)})
        self.assertTrue(np.isfinite(expected).all())
        np.testing.assert_allclose(y, expected, atol=1e-5, rtol=1e-4, equal_nan=False)

    def test_rows(self):
        root = self.build([value("x", ["n", "m"])], [mean()], [value("y", ["m"])])
        for x in [[[3]], [[3, -2, 0]], [[1], [2], [4]],
                  [[2**24, 4], [1, 5], [-2**24, -3]], np.arange(3072).reshape(3, 1024)]:
            self.compare(root, np.asarray(x, dtype=np.float32))

    def test_intermediate_overflow(self):
        root = self.build([value("x", [3, 1])], [mean()], [value("y", [1])])
        largest = np.finfo(np.float32).max
        x = np.array([[largest], [largest], [-largest]], dtype=np.float32)
        self.assertIn("nonfinite", self.run_model(root, x, reject=True))

    def test_unknown(self):
        for cast in [False, True]:
            nodes = [h.make_node("Cast", ["x"], ["u"], to=1), mean("u")] if cast else [mean()]
            root = self.build([value("x", [3])], nodes, [value("y", [])])
            y, = self.run_model(root, np.array([2**24, 1, -2**24], dtype=np.float32))
            self.assertEqual(y.shape, ())
            self.assertEqual(y, np.float32(1 / 3))
        inputs = [value("x", [3, 4]), h.make_tensor_value_info("i", 7, ["n"])]
        nodes = [h.make_node("Gather", ["x", "i"], ["u"]), mean("u")]
        root = self.build(inputs, nodes, [value("y", [4])])
        self.compare(root, np.arange(12, dtype=np.float32).reshape(3, 4), np.array([2, 0, 2], dtype=np.int64))
        for shape in [[], [2, 3, 4]]:
            nodes = [h.make_node("Cast", ["x"], ["u"], to=1), mean("u")]
            root = self.build([value("x", shape)], nodes, [value("y", [1])])
            self.assertIn("ReduceMean", self.run_model(root, np.ones(shape, np.float32), reject=True))

    def test_shape(self):
        nodes = [mean(dst="avg"), h.make_node("Shape", ["avg"], ["shape"])]
        root = self.build([value("x", ["n", 3])], nodes, [h.make_tensor_value_info("shape", 7, [1])])
        shape, = self.run_model(root, np.ones((2, 3), np.float32))
        np.testing.assert_equal(shape, [3])
        for axis in [0, 1]:
            nodes[1] = h.make_node("ReduceMean", ["avg"], ["y"], axes=[axis])
            self.build([value("x", [2, 3])], nodes, [value("y", [1])], reject=axis == 1)

    def test_reject(self):
        y = [value("y", [3])]
        for shape in [[], [2, 3, 4]]:
            self.build([value("x", shape)], [mean()], y, True)
        x = [value("x", [2, 3])]
        for version in [11, 17, 18]:
            self.build(x, [mean()], y, True, version)
        for attrs in [dict(axes=[0]), dict(axes=[0], keepdims=1), dict(axes=[-2], keepdims=0),
                      dict(axes=[0], keepdims=0, noop_with_empty_axes=0), dict(axes=[0, 1], keepdims=0)]:
            shape = [1, 3] if attrs.get("keepdims", 1) else [3]
            self.build(x, [h.make_node("ReduceMean", ["x"], ["y"], **attrs)], [value("y", shape)], True)
        self.build([h.make_tensor_value_info("x", 7, [2, 3])], [mean()], y, True)
        self.build(x, [mean()], [value("y", [2])], True)
        invalid = h.make_node("ReduceMean", ["x"], ["y"], axes=[0], keepdims=0.0)
        self.build(x, [invalid], y, True)

    def test_reuse(self):
        nodes = [mean(dst="first"), mean("x", "second"), h.make_node("Add", ["first", "second"], ["y"])]
        root = self.build([value("x", ["n", "m"])], nodes, [value(k, ["m"]) for k in ["first", "second", "y"]])
        (root / "model" / "rows_test.go").write_text('''package model
import ("math"; "slices"; "testing")
func TestRows(t *testing.T) {
 p,err:=Load("weights.bin");if err!=nil{t.Fatal(err)}
 x:=Tensor{[]int{2,1024},make([]float32,2048)}
 for i:=range x.Data{x.Data[i]=float32(i/1024+1)}
 old:=make([]float32,1024)
 for i:=range old{old[i]=17}
 w:=workspace{free:map[int][][]float32{1024:{old}},retained:1024}
 z:=reduceMeanRows(x,&w)
 if &z.Data[0]!=&old[0]{t.Fatal("workspace not reused")}
 for _,f:=range z.Data{if f!=1.5{t.Fatal(f)}}
 run:=func()(Output,error){return p.Run(t.Context(),Input{X:x})}
 a,err:=run();if err!=nil{t.Fatal(err)}
 a.First.Data[0]=9
 if a.Second.Data[0]!=1.5 || a.Y.Data[0]!=3 || !slices.Equal(x.Shape,[]int{2,1024}) || x.Data[0]!=1{t.Fatal("alias")}
 for _,v:=range []float32{math.MaxFloat32,float32(math.Inf(1)),float32(math.NaN())}{
  x.Data[0],x.Data[1024]=v,v
  if _,err:=run();err==nil{t.Fatal("accepted nonfinite")}
 }
 x.Data[0],x.Data[1024]=1,5
 b,err:=run();if err!=nil{t.Fatal(err)}
 if b.Y.Data[0]!=6 || a.Y.Data[0]!=3{t.Fatal("output changed")}
}
''')
        subprocess.run(["go", "test", "./model"], cwd=root, check=True)
