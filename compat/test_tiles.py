import os
import platform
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
            for i, (k, n) in enumerate(((256, 96), (512, 48), (258, 49), (258, 768),
                                        (256, 64), (256, 128), (256, 193), (256, 192),
                                        (512, 384), (255, 192), (257, 384))):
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
            self.assertTrue((root / "net/product_arm64.go").is_file())
            code = (root / "net/model.go").read_text()
            self.assertEqual(code.count("pack(p.weights["), 4)
            self.assertEqual(code.count(":= packedProduct("), 4)
            for i in range(11):
                call = "packedProduct" if i in (0, 1, 7, 8) else "matMul"
                self.assertIn(f":= {call}(in.X{i}, p.weights[{i}]", code)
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
 for _,n:=range []int{96,192,384}{testPackedRecovery(t,n)}
}
func testPackedRecovery(t *testing.T,n int){
 const k=768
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
func TestRecoveryColumns(t *testing.T){
 const m,k=7,768
 for _,n:=range []int{96,192,384}{
  x,w:=allocate[float32]([]int{m,k}),allocate[float32]([]int{k,n})
  for j:=range n{
   w.Data[255*n+j]=float32(2+j%7)
   w.Data[256*n+j]=-w.Data[255*n+j]
   w.Data[512*n+j]=float32(j+1)/512
  }
  for i:=range m{
   row:=x.Data[i*k:]
   row[255],row[256],row[512]=2e38,2e38,float32(i+1)
  }
  want:=matMul(x,w)
  pack(w)
  got:=packedProduct(x,w)
  for i,v:=range got.Data{
   if v!=want.Data[i]||v!=float32((i/n+1)*(i%n+1))/512{t.Fatal(n,i,v,want.Data[i])}
  }
 }
}
func TestProducts(t *testing.T){
 raw,err:=os.ReadFile("weights.bin");if err!=nil{t.Fatal(err)}
 p,err:=Load("weights.bin");if err!=nil{t.Fatal(err)}
 rng:=rand.New(rand.NewPCG(1,2))
 for _,m:=range []int{1,4,5,7,10,13}{
  data:=func(k int)Tensor{
   x:=Tensor{Shape:[]int{m,k},Data:make([]float32,m*k)}
   for i:=range x.Data{x.Data[i]=rng.Float32()-.5}
   return x
  }
  in:=Input{data(256),data(512),data(258),data(258),data(256),data(256),data(256),data(256),data(512),data(255),data(257)}
  out,err:=p.Run(context.Background(),in);if err!=nil{t.Fatal(err)}
  start:=0
  for i,x:=range []Tensor{in.X0,in.X1,in.X2,in.X3,in.X4,in.X5,in.X6,in.X7,in.X8,in.X9,in.X10}{
   got:=[]Tensor{out.Y0,out.Y1,out.Y2,out.Y3,out.Y4,out.Y5,out.Y6,out.Y7,out.Y8,out.Y9,out.Y10}[i]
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
func TestPanelWidth(t *testing.T){
 const k=512
 for n,width:=range map[int]int{96:48,192:64,384:64}{
  w:=allocate[float32]([]int{k,n})
  for i:=range w.Data{w.Data[i]=float32(i+1)}
  pack(w)
  for j:=0;j<n;j+=width{
   for l:=range k{
    for c:=range width{
     if w.Data[j*k+l*width+c]!=float32(l*n+j+c+1){t.Fatal(n,j,l,c)}
    }
   }
  }
 }
}
func TestOverwrite(t *testing.T){
 for _,n:=range []int{96,192,384}{testOverwrite(t,n)}
}
func testOverwrite(t *testing.T,n int){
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
            (root / "net/store_arm64_test.go").write_text('''//go:build goexperiment.simd

package net
import("math";"testing")
func TestPanelWidth(t *testing.T){
 const k=512
 for _,n:=range []int{48,96,192}{
  w:=allocate[float32]([]int{k,n})
  for i:=range w.Data{w.Data[i]=float32(i+1)}
  pack(w)
  for j:=0;j<n;j+=16{
   for l:=range k{
    for c:=range 16{
     if w.Data[j*k+l*16+c]!=float32(l*n+j+c+1){t.Fatal(n,j,l,c)}
    }
   }
  }
 }
}
func TestOverwrite(t *testing.T){
 for _,n:=range []int{48,96,192}{
  for _,k:=range []int{256,512,768}{
   for _,m:=range []int{1,2,3,4,5,6,7,8,9,15,16,17,19,20,31,32,33,35}{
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
     if math.Float32bits(v)!=math.Float32bits(want.Data[i]){t.Fatal(m,k,n,i,v,want.Data[i])}
    }
   }
  }
 }
}
func TestFusedColumns(t *testing.T){
 for _,n:=range []int{1,2,3,4,5,7,17,49}{
  w:=make([]float32,2*n)
  for j:=range n{w[j]=1;w[n+j]=math.Float32frombits(0x3f800001)}
  p:=make([]float32,n)
  rowProduct([]float32{-0x1p-60,1.5},w,p)
  for j,v:=range p{if math.Float32bits(v)!=0x3fc00001{t.Fatal(n,j,v)}}
 }
}
func TestFusedRounding(t *testing.T){
 const k,n=256,48
 x,w:=allocate[float32]([]int{1,k}),allocate[float32]([]int{k,n})
 x.Data[0],x.Data[1]=-0x1p-60,1.5
 for j:=range n{w.Data[j]=1;w.Data[n+j]=math.Float32frombits(0x3f800001)}
 dynamic:=matMul(x,w)
 pack(w)
 for i,v:=range packedProduct(x,w).Data{
  // ONNX Runtime 1.32.0 on arm64 rounds once and returns this value.
  if math.Float32bits(v)!=0x3fc00001||math.Float32bits(dynamic.Data[i])!=0x3fc00001{t.Fatal(i,v,dynamic.Data[i])}
 }
}
func TestPartialRows(t *testing.T){
 for n:=1;n<=51;n++{
  for _,k:=range []int{1,2,255,256}{
   a,w:=make([]float32,k),make([]float32,k*n)
   for i:=range a{a[i]=float32(i%13-6)/7}
   for i:=range w{w[i]=float32(i%17-8)/19}
   raw,want:=make([]float32,n+2),make([]float32,n+2)
   for i:=range raw{raw[i]=float32(1+i);want[i]=raw[i]}
   rowProduct(a,w,raw[1:n+1:n+1])
   scalarRow(a,w,want[1:n+1:n+1])
   for i,v:=range raw{if math.Float32bits(v)!=math.Float32bits(want[i]){t.Fatal(n,k,i,v,want[i])}}
  }
 }
}
''')
            env = dict(os.environ, GOWORK="off", CGO_ENABLED="0", GOFLAGS="-buildvcs=false")
            subprocess.run(["go", "test", "."], cwd=root / "net", check=True, env=env)
            arm = dict(env, GOOS="linux", GOARCH="arm64", GOEXPERIMENT="simd")
            subprocess.run(["go", "test", "-c", "-o", "arm.test", "."],
                           cwd=root / "net", check=True, env=arm)
            if platform.machine() in ("arm64", "aarch64"):
                subprocess.run(["go", "test", "."], cwd=root / "net", check=True,
                               env=dict(env, GOEXPERIMENT="simd"))
            env = dict(os.environ, GOWORK="off", CGO_ENABLED="0", GOFLAGS="-buildvcs=false",
                       GOOS="linux", GOARCH="amd64", GOAMD64="v4", GOEXPERIMENT="simd")
            subprocess.run(["go", "test", "-c", "-o", "tile.test", "."],
                           cwd=root / "net", check=True, env=env)
            info = Path("/proc/cpuinfo")
            flags = {"avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl"}
            if info.exists() and flags.issubset(info.read_text().split()):
                subprocess.run(["./tile.test"], cwd=root / "net", check=True)

    def test_v3_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cli = root / "onnx2go"
            subprocess.run(["go", "build", "-o", cli, "./cmd/onnx2go"],
                           cwd=Path(__file__).resolve().parents[1], check=True)
            x = h.make_tensor_value_info("x", 1, [1, 2])
            w = h.make_tensor_value_info("w", 1, [2, "N"])
            nodes = [h.make_node("MatMul", ["x", "w"], ["product"]),
                     h.make_node("Add", ["product", "offset"], ["sum"]),
                     h.make_node("Equal", ["product", "limit"], ["same"]),
                     h.make_node("Cast", ["sum"], ["integer"], to=7)]
            weights = [h.make_tensor("offset", 1, [], [0.5 - 2**-22]),
                       h.make_tensor("limit", 1, [], [1.5 + 2**-22])]
            outputs = [h.make_tensor_value_info(name, kind, [1, "N"]) for name, kind in
                       (("product", 1), ("sum", 1), ("same", 9), ("integer", 7))]

            def generate(name, graph):
                model = h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=9)
                onnx.save(model, root / "test.onnx")
                dest = root / name / "net"
                dest.parent.mkdir()
                subprocess.run([cli, "generate", root / "test.onnx", "--aot", "--output", dest],
                               check=True)
                return dest

            unused = generate("unused", h.make_graph([h.make_node("Relu", ["x"], ["y"])],
                              "relu", [x], [h.make_tensor_value_info("y", 1, [1, 2])]))
            self.assertFalse((unused / "row_v3_amd64.go").exists())
            env = dict(os.environ, GOWORK="off", CGO_ENABLED="0", GOFLAGS="-buildvcs=false",
                       GOOS="linux", GOARCH="amd64", GOAMD64="v3", GOEXPERIMENT="simd")
            info = Path("/proc/cpuinfo")
            flags = {"avx2", "fma", "bmi1", "bmi2", "f16c", "abm", "movbe", "xsave"}
            for name, public in (("all", outputs), ("final", outputs[2:])):
                dest = generate(name, h.make_graph(nodes, "rounding", [x, w], public, weights))
                self.assertTrue((dest / "row_v3_amd64.go").exists())
                intermediate = """
   if math.Float32bits(out.Product.Data[j])!=0x3fc00002 || out.Sum.Data[j]!=2 {t.Fatal(n,j)}
""" if name == "all" else ""
                (dest / "rows_test.go").write_text('''package net
import("context";"math";"testing";"slices")
func TestRounding(t *testing.T){
 p,err:=Load("weights.bin");if err!=nil{t.Fatal(err)}
 for _,n:=range []int{3,4,5,7,8,9,15,16,17,20}{
  x:=Tensor{[]int{1,2},[]float32{-0x1p-60,1.5}}
  w:=allocate[float32]([]int{2,n})
  for j:=range n{w.Data[j]=1;w.Data[n+j]=math.Float32frombits(0x3f800001)}
  out,err:=p.Run(context.Background(),Input{X:x,W:w});if err!=nil{t.Fatal(err)}
  for j:=range n{
   if !out.Same.Data[j]||out.Integer.Data[j]!=2{t.Fatal(n,j)}
''' + intermediate + '''
  }
 }
}
func TestPartial(t *testing.T){
 for n:=1;n<=51;n++{
  x,w:=allocate[float32]([]int{1,513}),allocate[float32]([]int{513,n})
  x.Data[255],x.Data[256],x.Data[512]=2e38,2e38,1
  for j:=range n{w.Data[255*n+j]=2;w.Data[256*n+j]=-2;w.Data[512*n+j]=float32(j+1)}
  for j,v:=range matMul(x,w).Data{if v!=float32(j+1){t.Fatal(n,j,v)}}
  w.Data[256*n+n-1]=2
  if finite(matMul(x,w))==nil{t.Fatal("overflow accepted")}
  for _,k:=range []int{1,2,255,256,257,513}{
   a,w:=make([]float32,k),make([]float32,k*n)
   for i:=range a{a[i]=float32(i%13-6)/7}
   for i:=range w{w[i]=float32(i%17-8)/19}
   ax,wx:=slices.Clone(a),slices.Clone(w)
   raw:=make([]float32,n+2)
   for i:=range raw{raw[i]=float32(1+i)}
   p:=raw[1:n+1:n+1]
   want:=slices.Clone(p)
   for j:=0;j<k;j+=256{
    end:=min(j+256,k)
    scalarRow(a[j:end],w[j*n:end*n],want)
    rowProduct(a[j:end],w[j*n:end*n],p)
    for i,v:=range p{if math.Float32bits(v)!=math.Float32bits(want[i]){t.Fatal(n,k,j,i,v,want[i])}}
    if raw[0]!=1||raw[n+1]!=float32(n+2)||!slices.Equal(a,ax)||!slices.Equal(w,wx){t.Fatal(n,k)}
   }
  }
 }
}
''')
                subprocess.run(["go", "test", "-c", "-o", "rows.test", "."], cwd=dest, env=env, check=True)
                if info.exists() and flags.issubset(info.read_text().split()):
                    subprocess.run(["./rows.test"], cwd=dest, check=True)
