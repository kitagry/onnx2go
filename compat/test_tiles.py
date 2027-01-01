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
   rowProduct(a,b,p,k,n,k)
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
func TestDynamic(t *testing.T){
 for _,n:=range []int{15,16,17,20,63,64,65}{
  for _,m:=range []int{3,4,5,6,7,8}{
   for _,k:=range []int{20,255,256,257,513}{
    x:=allocate[float32]([]int{2,1,m,k})
    w:=allocate[float32]([]int{3,k,n})
    for b:=0;b<2;b++{for i:=0;i<m*k;i++{x.Data[b*m*k+i]=float32((i%19-9)*(b+1))/8}}
    for b:=0;b<3;b++{for i:=0;i<k*n;i++{w.Data[b*k*n+i]=float32((i%13-6)*(b+2))/16}}
    for b:=0;b<3;b++{for j:=range k{w.Data[(b*k+j)*n]=math.Float32frombits(0x80000000)}}
    for i:=range 2*m{x.Data[(i+1)*k-1]=-.25}
    for b:=range 3{for j:=range k{w.Data[(b*k+j)*n+1]=0};w.Data[((b+1)*k-1)*n+1]=math.SmallestNonzeroFloat32}
    count:=6*m*n
    raw:=make([]float32,count+2)
    for j:=range raw{raw[j]=99}
    ws:=workspace{free:map[int][][]float32{count:{raw[1:count+1:count+1]}},retained:count}
    got:=matMul(x,w,&ws)
    if !slices.Equal(got.Shape,[]int{2,3,m,n})||raw[0]!=99||raw[count+1]!=99{t.Fatal("shape/guard",m,n,k)}
    if count>=minBufferSize && &got.Data[0]!=&raw[1]{t.Fatal("reuse")}
    for bi:=range 2{for bj:=range 3{for r:=range m{
     want,p:=make([]float32,n),make([]float32,n)
     for start:=0;start<k;start+=256{
      clear(p)
      row:=x.Data[(bi*m+r)*k:][:k]
      scalarRow(row[start:min(k,start+256)],w.Data[(bj*k+start)*n:],p)
      for j,v:=range p{want[j]+=v}
     }
     for j,v:=range want{
      actual:=got.Data[((bi*3+bj)*m+r)*n+j]
      if math.Float32bits(v)!=math.Float32bits(actual){t.Fatal(n,m,k,bi,bj,r,j,v,actual)}
     }
    }}}
   }
  }
 }
}
func TestDynamicRecovery(t *testing.T){
 for _,n:=range []int{7,8,9,15,16,17,20,63,64,65}{
  for _,m:=range []int{2,3,4,5,6,7,9}{
   x,w:=allocate[float32]([]int{2,m,768}),allocate[float32]([]int{2,768,n})
   for i:=range w.Data{w.Data[i]=1}
   for i:=range m{
    r:=x.Data[i*768:]
    r[255],r[256],r[257],r[512]=1e10,-1e10,1,9
    r=x.Data[(m+i)*768:]
    r[255],r[256],r[257]=-2e38,2e38,2e38
   }
   y:=matMul(x,w)
   for i,v:=range y.Data{if i<m*n&&v!=9||i>=m*n&&v!=2e38{t.Fatal(n,m,i,v)}}
  }
 }
}
func TestPackedRecovery(t *testing.T){
 const k,n=768,96
 w:=allocate[float32]([]int{k,n})
 for i:=range w.Data{w.Data[i]=1}
 pack(w)
 for _,m:=range []int{6,7,8}{
  x,old:=allocate[float32]([]int{m,k}),allocate[float32]([]int{m,n})
  for i:=range old.Data{old.Data[i]=91}
  for i:=range m{
   row:=x.Data[i*k:][:k]
   if i%2==0{row[255],row[256],row[257],row[512]=1e10,-1e10,1,9}else{
    row[255],row[256],row[257]=-2e38,2e38,2e38
   }
  }
  var ws workspace
  ws.free=map[int][][]float32{m*n:{old.Data}}
  ws.retained=m*n
  got:=packedProduct(x,w,&ws)
  if &old.Data[0]!=&got.Data[0]{t.Fatal("reuse")}
  for i,v:=range got.Data{if i/n%2==0&&v!=9||i/n%2==1&&v!=2e38{t.Fatal(m,i,v)}}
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
            (root / "net/store_amd64_test.go").write_text('''//go:build goexperiment.simd && amd64.v4

package net
import("math";"testing")
func TestGroupedWidth(t *testing.T){
 var buf rowBuffer
 for _,m:=range []int{3,4,5,8}{
  for _,n:=range []int{15,16,20,63,64,65,768}{
   p:=buf.partial(m,n)
   if m>=4&&n>=16&&n<=64{
    if len(p)!=4*n||&p[0]!=&buf[0]{t.Fatal(m,n,len(p))}
   }else if len(p)!=n{t.Fatal(m,n,len(p))}
  }
 }
}
func TestOverwrite(t *testing.T){
 const n=96
 for _,k:=range []int{256,512,768}{
  for _,m:=range []int{1,2,3,4,5,6,7,8,11,17}{
   x,w:=allocate[float32]([]int{m,k}),allocate[float32]([]int{k,n})
   for i:=range x.Data{x.Data[i]=float32(i%113-56)/16}
   for i:=range w.Data{w.Data[i]=float32(i%83-41)/32}
   for i:=range m{x.Data[(i+1)*k-1]=-.25}
   for i:=range k{w.Data[i*n]=math.Float32frombits(0x80000000);w.Data[i*n+1]=0}
   w.Data[(k-1)*n+1]=math.SmallestNonzeroFloat32
   want:=matMul(x,w)
   pack(w)
   dirty:=make([]float32,m*n)
   for i:=range dirty{dirty[i]=123}
   tiled(x.Data,w.Data,dirty,m,k,n)
   for i,v:=range dirty{
    if math.Float32bits(v)!=math.Float32bits(want.Data[i]){t.Fatal(m,k,i,v,want.Data[i])}
   }
  }
 }
}
''')
            (root / "net/row_default_test.go").write_text('''//go:build !goexperiment.simd || !amd64.v4

package net
import "testing"
func TestSingleRowBuffer(t *testing.T){
 var buf rowBuffer
 if len(buf)!=0||len(buf.partial(8,64))!=64{t.Fatal("unexpected scratch size")}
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
