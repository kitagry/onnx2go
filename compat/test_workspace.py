import os
import re
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import onnx
from onnx import helper as h


class TestWorkspace(unittest.TestCase):
    def test_alias_lifetimes(self):
        def node(op, args, output):
            return h.make_node(op, args.split(), [output])

        nodes = [
            node("Reshape", "x dims", "inputview"),
            node("Unsqueeze", "bias zero", "biasview"),
            node("Add", "inputview biasview", "base"),
            node("Unsqueeze", "base one", "saved"),
            node("Mul", "x x", "square"),
            node("Reshape", "square dims", "r"),
            node("Unsqueeze", "r one", "q"),
            node("Squeeze", "q one", "s"),
            node("Reshape", "square dims", "branch"),
            node("Add", "branch branch", "twice"),
            node("Add", "twice x", "other"),
            node("Add", "s other", "last"),
            node("Add", "base last", "d"),
            h.make_node("Split", ["d", "sizes"], ["a", "b"], axis=1),
            h.make_node("Concat", ["a", "b"], ["joined"], axis=1),
            node("Unsqueeze", "b one", "wide"),
            node("Squeeze", "wide one", "narrow"),
            node("Add", "narrow narrow", "pair"),
            node("Add", "pair narrow", "triple"),
            h.make_node("Concat", ["triple", "triple"], ["extra"], axis=1),
            node("Add", "joined extra", "total"),
            node("Slice", "total zero width one", "copy"),
            node("MatMul", "copy w", "y"),
        ]
        inputs = [h.make_tensor_value_info("x", 1, ["B", 256])]
        outputs = [h.make_tensor_value_info("saved", 1, ["B", 1, 256]),
                   h.make_tensor_value_info("y", 1, ["B", 48])]
        weights = [onnx.numpy_helper.from_array(np.asarray(data), key) for key, data in (
            ("sizes", [128, 128]), ("width", [256]), ("dims", [-1, 256]), ("zero", [0]), ("one", [1]),
            ("bias", np.ones(256, np.float32)), ("w", np.ones((256, 48), np.float32)))]
        model = h.make_model(h.make_graph(nodes, "views", inputs, outputs, weights),
                             opset_imports=[h.make_opsetid("", 18)], ir_version=9)
        onnx.checker.check_model(model)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            net = root / "net"
            onnx.save(model, root / "test.onnx")
            subprocess.run(["go", "run", "./cmd/onnx2go", "generate", root / "test.onnx",
                            "--aot", "--output", net], check=True, cwd=Path(__file__).resolve().parents[1])
            code = (net / "model.go").read_text()
            releases = {}
            current = None
            for line in code.splitlines():
                if op := re.match(r"\s*(v\d+) :=", line):
                    current = op[1]
                if release := re.search(r"ws\.release\(([^)]+)\)", line):
                    releases.setdefault(release[1], []).append(current)
            self.assertEqual(releases.get("v4"), ["v11"])
            self.assertEqual(releases.get("v13[0]"), ["v14"])
            self.assertEqual(releases.get("v13[1]"), ["v18"])
            self.assertEqual(releases.get("v14"), ["v20"])
            for name in ("v0", "v1", "v2", "v3", "v15", "v16", "v22"):
                self.assertNotIn("ws.release(" + name + ")", code)
            (net / "workspace_test.go").write_text('''package net
import("context";"slices";"sync";"testing")
func TestCapacityClasses(t *testing.T){
 var ws workspace
 var buffers []Tensor
 for n:=512;n<544;n++{
  x:=allocate[float32]([]int{n})
  buffers=append(buffers,x)
  ws.release(x)
 }
 for _,x:=range buffers{
  data:=ws.take(len(x.Data))
  if &data[0]!=&x.Data[0]{t.Fatal("discarded matching capacity",len(data))}
 }
 if ws.retained!=0{t.Fatal("stale accounting",ws.retained)}
}
func TestRetainedCapacity(t *testing.T){
 var ws workspace
 const limit=1<<22
 ws.release(Tensor{[]int{512},make([]float32,512,limit)})
 other:=allocate[float32]([]int{1024})
 ws.release(other)
 if ws.retained>limit||&ws.take(1024)[0]==&other.Data[0]{t.Fatal("retained floats",ws.retained)}
 if got:=cap(ws.take(512));got!=512{t.Fatal("oversized backing array",got)}
 if got:=cap(ws.take(limit));got!=limit||ws.retained!=0{t.Fatal("lost exact match",got,ws.retained)}
}
func TestReusedProduct(t *testing.T){
 for _,product:=range []func(Tensor,Tensor,...*workspace)Tensor{matMul,packedProduct}{
  for _,n:=range []int{48,96}{
   var ws workspace
   x:=allocate[float32]([]int{17,256})
   w:=allocate[float32]([]int{256,n})
   old:=allocate[float32]([]int{17,n})
   for i:=range old.Data{old.Data[i]=9}
   ws.release(old)
   y:=product(x,w,&ws)
   if &y.Data[0]!=&old.Data[0]{t.Fatal("missing reuse")}
   for _,v:=range y.Data{if v!=0{t.Fatal("stale sum",v)}}
  }
 }
}
func TestRuns(t *testing.T){
 p,err:=Load("weights.bin");if err!=nil{t.Fatal(err)}
 weights:=make([][]float32,len(p.weights))
 for i,w:=range p.weights{weights[i]=slices.Clone(w.Data)}
 run:=func(b int,v float32)Output{
  x:=allocate[float32]([]int{b,256})
  for i:=range x.Data{x.Data[i]=v}
  y,err:=p.Run(context.Background(),Input{X:x});if err!=nil{t.Error(err);return Output{}}
  if !slices.Equal(y.Saved.Shape,[]int{b,1,256})||!slices.Equal(y.Y.Shape,[]int{b,48}){t.Error("shape")}
  for _,f:=range x.Data{if f!=v{t.Error("input");break}}
  for _,f:=range y.Saved.Data{if f!=v+1{t.Error("saved",f,v);break}}
  for _,f:=range y.Y.Data{if f!=1024*(3*v*v+2*v+1){t.Error("product",f,v);break}}
  return y
 }
 first:=run(15,1)
 saved,result:=slices.Clone(first.Saved.Data),slices.Clone(first.Y.Data)
 run(15,2)
 var g sync.WaitGroup
 for i,b:=range []int{1,2,7,15,16,17,21,31}{
  g.Go(func(){run(b,float32(i+2))})
 }
 g.Wait()
 if !slices.Equal(first.Saved.Data,saved)||!slices.Equal(first.Y.Data,result){t.Fatal("previous output")}
 for i,w:=range p.weights{if !slices.Equal(weights[i],w.Data){t.Fatal("weights")}}
}
''')
            env = dict(os.environ, GOWORK="off", GOFLAGS="-buildvcs=false")
            subprocess.run(["go", "test", "."], cwd=net, check=True, env=env)
            if subprocess.check_output(["go", "env", "CGO_ENABLED"], env=env).strip() == b"1":
                subprocess.run(["go", "test", "-race", "."], cwd=net, check=True, env=env)
            info = Path("/proc/cpuinfo")
            flags = {"avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl"}
            if info.exists() and flags.issubset(info.read_text().split()):
                subprocess.run(["go", "test", "."], cwd=net, check=True,
                               env=dict(env, CGO_ENABLED="0", GOAMD64="v4", GOEXPERIMENT="simd"))
