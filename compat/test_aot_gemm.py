from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import onnx
from onnx import helper as h
import onnxruntime as ort


ROOT = Path(__file__).resolve().parents[1]


def tensor(name, shape, kind=1):
    return h.make_tensor_value_info(name, kind, shape)


class TestGemm(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.cli = Path(directory.name) / "onnx2go"
        subprocess.run(["go", "build", "-o", cls.cli, "./cmd/onnx2go"],
                       cwd=ROOT, check=True)

    def generate(self, graph, version=17, reject=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "go.mod").write_text("module example.org/client\n\ngo 1.27.0\n")
        model = h.make_model(graph, opset_imports=[h.make_opsetid("", version)], ir_version=9)
        if not reject:
            onnx.checker.check_model(model)
        onnx.save(model, root / "input.onnx")
        result = subprocess.run([self.cli, "generate", "input.onnx", "--aot", "--output", "net"],
                                cwd=root, capture_output=True, text=True)
        self.assertEqual(result.returncode == 0, not reject, result.stderr)
        self.assertEqual((root / "net").exists(), not reject)
        return root, model

    def test_versions(self):
        for version in (11, 14, 17, 18):
            with self.subTest(version=version):
                attrs = {} if version in (11, 17) else dict(transA=0, alpha=1., beta=1.)
                node = h.make_node("Gemm", ["x", "w", "b"], ["y"], transB=1, **attrs)
                weights = [h.make_tensor("w", 1, [2, 3], [1, -2, 3, 4, 0, -1]),
                           h.make_tensor("b", 1, [2], [0.25, -1])]
                graph = h.make_graph([node], "linear", [tensor("x", ["m", 3])],
                                     [tensor("y", ["m", 2])], weights)
                root, model = self.generate(graph, version)
                (root / "main.go").write_text("""package main
import ("context"; "encoding/binary"; "os"; "example.org/client/net")
func main(){
 p,err:=net.Load("net/weights.bin"); if err!=nil{panic(err)}
 for _,m:=range []int{1,257}{
  x:=net.Tensor{Shape:[]int{m,3},Data:make([]float32,m*3)}
  for i:=range x.Data{x.Data[i]=float32(i%17-8)/8}
  y,err:=p.Run(context.Background(),net.Input{X:x});if err!=nil{panic(err)}
  if err:=binary.Write(os.Stdout,binary.LittleEndian,y.Y.Data);err!=nil{panic(err)}
 }
}
""")
                session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
                expected = []
                for m in (1, 257):
                    x = ((np.arange(m*3) % 17 - 8) / 8).astype(np.float32).reshape(m, 3)
                    expected.append(session.run(None, {"x": x})[0].ravel())
                data = subprocess.check_output(["go", "run", "."], cwd=root)
                np.testing.assert_allclose(np.frombuffer(data, "<f4"), np.concatenate(expected),
                                           rtol=1e-4, atol=1e-5, equal_nan=False)

    def test_reject(self):
        shapes = ([2, 3], [4, 3], [4])
        supported = dict(transB=1)
        for attributes in ({}, dict(transB=0), dict(transB=2), dict(transB=1, transA=1),
                           dict(transB=1, alpha=2.), dict(transB=1, beta=0.),
                           dict(transB=1, beta=1), dict(transB=1, unknown=0)):
            self.reject(shapes, attributes)
        for invalid in (([3], [4, 3], [4]), ([2, 3], [4, 3, 1], [4]),
                        ([2, 3], [4, 3], [1, 4]), ([2, 3], [4, 3], []),
                        ([2, 2], [4, 3], [4]), ([2, 3], [4, 3], [3]),
                        ([2, 3], [4, 3])):
            self.reject(invalid, supported)
        for index in range(3):
            self.reject(shapes, supported, index)

    def reject(self, shapes, attrs, wrong_type=None):
        with self.subTest(shapes=shapes, attrs=attrs, wrong_type=wrong_type):
            inputs = [tensor(name, shape, 7 if i == wrong_type else 1)
                      for i, (name, shape) in enumerate(zip("abc", shapes))]
            node = h.make_node("Gemm", [x.name for x in inputs], ["y"], **attrs)
            self.generate(h.make_graph([node], "invalid", inputs, [tensor("y", [2, 4])]),
                          reject=True)

    def test_dynamic(self):
        inputs = [tensor("a", ["m", "k"]), tensor("b", ["n", "q"]), tensor("c", ["p"])]
        node = h.make_node("Gemm", ["a", "b", "c"], ["y"], transB=1)
        root, _ = self.generate(h.make_graph([node], "dynamic", inputs, [tensor("y", ["m", "n"])]))
        (root / "main.go").write_text("""package main
import ("context"; "example.org/client/net")
func main(){
 p,err:=net.Load("net/weights.bin"); if err!=nil{panic(err)}
 for _,s:=range [][2]int{{3,4},{2,4},{3,3}}{
  x:=net.Input{
   A:net.Tensor{Shape:[]int{2,3},Data:make([]float32,6)},
   B:net.Tensor{Shape:[]int{4,s[0]},Data:make([]float32,4*s[0])},
   C:net.Tensor{Shape:[]int{s[1]},Data:make([]float32,s[1])},
  }
  _,err:=p.Run(context.Background(),x)
  if (err==nil)!=(s==[2]int{3,4}){panic("unexpected shape result")}
 }
}
""")
        subprocess.run(["go", "run", "."], cwd=root, check=True)

    def test_shared(self):
        w = np.arange(256 * 48, dtype=np.float32).reshape(256, 48) % 11 - 5
        weights = [onnx.numpy_helper.from_array(w, "w"),
                   h.make_tensor("b", 1, [256], [2] * 256),
                   h.make_tensor("shape", 7, [2], [2, 256])]
        nodes = [h.make_node("Gemm", ["x", "w", "b"], ["first"], transB=1),
                 h.make_node("Reshape", ["first", "shape"], ["held"]),
                 h.make_node("MatMul", ["first", "w"], ["middle"]),
                 h.make_node("Gemm", ["middle", "w", "b"], ["second"], transB=1),
                 h.make_node("Add", ["second", "first"], ["sum"]),
                 h.make_node("Gemm", ["x", "w", "b"], ["last"], transB=1)]
        graph = h.make_graph(nodes, "shared", [tensor("x", [2, 48])],
                             [tensor(y, [2, 256]) for y in ("held", "sum", "last")], weights)
        root, model = self.generate(graph)
        code = (root / "net/model.go").read_text()
        self.assertNotIn("packedProduct(", code)
        self.assertRegex(code, r"gemm\(.*?, &ws\)")
        (root / "main.go").write_text("""package main
import ("context"; "encoding/binary"; "os"; "example.org/client/net")
func main(){
 p,err:=net.Load("net/weights.bin"); if err!=nil{panic(err)}
 x:=net.Tensor{Shape:[]int{2,48},Data:make([]float32,96)}
 for i:=range x.Data{x.Data[i]=float32(i%7)}
 y,err:=p.Run(context.Background(),net.Input{X:x}); if err!=nil{panic(err)}
 for _,v:=range []net.Tensor{y.Held,y.Sum,y.Last}{
  if err:=binary.Write(os.Stdout,binary.LittleEndian,v.Data);err!=nil{panic(err)}
 }
}
""")
        session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
        expected = session.run(None, {"x": np.arange(96, dtype=np.float32).reshape(2, 48) % 7})
        actual = subprocess.check_output(["go", "run", "."], cwd=root)
        np.testing.assert_array_equal(np.frombuffer(actual, "<f4"), np.ravel(expected))
        (root / "net/gemm_test.go").write_text("""package net
import ("testing"; "slices")
func TestReuse(t *testing.T){
 var ws workspace
 a:=Tensor{Shape:[]int{2,1},Data:[]float32{1,2}}
 b:=Tensor{Shape:[]int{256,1},Data:make([]float32,256)}
 c:=Tensor{Shape:[]int{256},Data:make([]float32,256)}
 for i:=range b.Data{b.Data[i]=float32(i);c.Data[i]=3}
 old:=allocate[float32]([]int{2,256})
 for i:=range old.Data{old.Data[i]=99}
 ws.release(old)
 y:=gemm(a,b,c,&ws)
 if !slices.Equal(y.Shape,[]int{2,256}) || &y.Data[0]!=&old.Data[0]{t.Fatal("buffer not reused")}
 for i,v:=range y.Data{if v!=float32((i/256+1)*(i%256)+3){t.Fatal(i,v)}}
 clear(y.Data)
 if !slices.Equal(a.Data,[]float32{1,2}){t.Fatal("changed A")}
 for i:=range b.Data{if b.Data[i]!=float32(i)||c.Data[i]!=3{t.Fatal("changed B or C")}}
}
""")
        subprocess.run(["go", "test", "./net"], cwd=root, check=True)
