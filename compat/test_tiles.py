import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import onnx
from onnx import helper as h


class TestTiles(unittest.TestCase):
    def test_products(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            nodes, weights, outputs, inputs = [], [], [], []
            for i, (k, n) in enumerate(((256, 96), (512, 48), (258, 49), (258, 768))):
                x, w, y = (f"{prefix}{i}" for prefix in "xwy")
                inputs.append(h.make_tensor_value_info(x, 1, ["B", k]))
                outputs.append(h.make_tensor_value_info(y, 1, ["B", n]))
                values = np.random.default_rng(i).normal(size=(k, n)).astype(np.float32)
                weights.append(onnx.numpy_helper.from_array(values, w))
                nodes.append(h.make_node("MatMul", [x, w], [y]))
            outputs.append(h.make_tensor_value_info("shared", 1, [256, 48]))
            weights.append(onnx.numpy_helper.from_array(np.ones((256, 48), dtype=np.float32), "shared"))
            nodes.append(h.make_node("MatMul", ["x0", "shared"], ["also"]))
            outputs.append(h.make_tensor_value_info("also", 1, ["B", 48]))
            model = h.make_model(h.make_graph(nodes, "tiles", inputs, outputs, weights),
                                 opset_imports=[h.make_opsetid("", 18)], ir_version=9)
            onnx.save(model, root / "test.onnx")
            subprocess.run(["go", "run", "./cmd/onnx2go", "generate", root / "test.onnx",
                            "--aot", "--output", root / "net"], check=True,
                           cwd=Path(__file__).resolve().parents[1])
            self.assertTrue((root / "net/product_amd64.go").is_file())
            code = (root / "net/model.go").read_text()
            self.assertEqual(code.count("pack(p.weights["), 2)
            self.assertEqual(code.count(":= packedProduct("), 2)
            (root / "net/tiles_test.go").write_text('''package net
import("context";"os";"encoding/binary";"math";"math/rand/v2";"slices";"testing")
func TestDynamicRows(t *testing.T){
 for _,n:=range []int{1,15,16,20,32,33,48,64,97,768}{
  for _,k:=range []int{1,20,64,256}{
   a,b,p:=make([]float32,k),make([]float32,k*n),make([]float32,n)
   for i:=range a{a[i]=float32(i%7-3)/7}
   for i:=range b{b[i]=float32(i%11-5)/11}
   rowProduct(a,b,p)
   for j,v:=range p{
    var ref float32
    for i,x:=range a{ref=float32(math.FMA(float64(x),float64(b[i*n+j]),float64(ref)))}
    if v!=ref{t.Fatal(k,n,j,v,ref)}
   }
  }
  x:=allocate[float32]([]int{2,1,1,258})
  w:=allocate[float32]([]int{3,258,n})
  for i:=range w.Data{w.Data[i]=1}
  copy(x.Data[255:],[]float32{1e10,-1e10,1})
  copy(x.Data[513:],[]float32{-2e38,2e38,2e38})
  y:=matMul(x,w)
  for i,v:=range y.Data{
   if i<3*n && v!=0 || i>=3*n && v!=2e38{t.Fatal(n,i,v)}
  }
 }
}
func TestPackedRecovery(t *testing.T){
 const k=768
 for _,n:=range []int{48,96,144}{
  for _,m:=range []int{1,4,5,6,11}{
   x:=allocate[float32]([]int{m,k})
   w:=allocate[float32]([]int{k,n})
   for j:=range n{
    w.Data[255*n+j],w.Data[256*n+j],w.Data[257*n+j]=1,1,1
   }
   for _,j:=range []int{0,17,n-1}{
    w.Data[j],w.Data[258*n+j],w.Data[512*n+j]=2,-2,float32(j%2+1)/2
   }
   pack(w)
   for i:=range m{
    row:=x.Data[i*k:]
    row[255],row[256],row[257]=1e10,-1e10,1
   }
   for _,v:=range packedProduct(x,w).Data{if v!=0{t.Fatal("block order",m,n,v)}}
   clear(x.Data)
   for _,i:=range []int{0,m-1}{
    row:=x.Data[i*k:]
    row[0],row[258],row[512]=2e38,2e38,2e38
   }
   y:=packedProduct(x,w)
   for i,v:=range y.Data{
    r,j:=i/n,i%n
    var want float32
    if (r==0||r==m-1)&&(j==0||j==17||j==n-1){want=2e38*(float32(j%2+1)/2)}
    if v!=want{t.Fatal("recovery",m,n,i,v,want)}
   }
  }
 }
}
func TestProducts(t *testing.T){
 raw,err:=os.ReadFile("weights.bin");if err!=nil{t.Fatal(err)}
 p,err:=Load("weights.bin");if err!=nil{t.Fatal(err)}
 for _,m:=range []int{1,4,5,7,10,13}{
  data:=func(k int)Tensor{
   x:=Tensor{Shape:[]int{m,k},Data:make([]float32,m*k)}
   for i:=range x.Data{x.Data[i]=rand.Float32()-.5}
   return x
  }
  in:=Input{data(256),data(512),data(258),data(258)}
  out,err:=p.Run(context.Background(),in);if err!=nil{t.Fatal(err)}
  start:=0
  for i,x:=range []Tensor{in.X0,in.X1,in.X2,in.X3}{
   got:=[]Tensor{out.Y0,out.Y1,out.Y2,out.Y3}[i]
   w:=p.weights[i]
   w.Data=make([]float32,len(w.Data))
   for j:=range w.Data{w.Data[j]=math.Float32frombits(binary.LittleEndian.Uint32(raw[start:]));start+=4}
   k,n:=w.Shape[0],w.Shape[1]
   want:=allocate[float32]([]int{m,n})
   partial:=make([]float32,n)
   for row:=range m{
    for start:=0;start<k;start+=256{
     clear(partial)
     scalarRow(x.Data[row*k+start:row*k+min(k,start+256)],w.Data[start*n:],partial)
     for j,v:=range partial{want.Data[row*n+j]+=v}
    }
   }
   if !slices.Equal(got.Data,want.Data)||!slices.Equal(got.Shape,want.Shape){t.Fatalf("%d rows product %d",m,i)}
  }
 }
}''')
            (root / "net/panel_amd64_test.go").write_text('''//go:build goexperiment.simd && amd64.v4

package net
import ("testing";"math")
func TestRecoveryStart(t *testing.T){
 data:=make([]float32,35)
 data[34]=float32(math.Inf(1))
 if recoveryStart(data)!=32{t.Fatal("unchecked tail")}
 data[18]=float32(math.NaN())
 if recoveryStart(data)!=0{t.Fatal("unknown nonfinite position")}
}
''')
            subprocess.run(["go", "test", "."], cwd=root / "net", check=True,
                           env=dict(os.environ, GOWORK="off", CGO_ENABLED="0", GOFLAGS="-buildvcs=false"))
            env = dict(os.environ, GOWORK="off", CGO_ENABLED="0", GOFLAGS="-buildvcs=false",
                       GOOS="linux", GOARCH="amd64", GOAMD64="v4", GOEXPERIMENT="simd")
            subprocess.run(["go", "test", "-c", "-o", "tile.test", "."],
                           cwd=root / "net", check=True, env=env)
            info = Path("/proc/cpuinfo")
            flags = {"avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl"}
            if info.exists() and flags.issubset(info.read_text().split()):
                subprocess.run(["./tile.test"], cwd=root / "net", check=True)
