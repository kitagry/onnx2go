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

    const("forty", np.float32(41))
    const("unit", np.float32(1))
    op("Div", "forty forty", "ratio")
    op("Equal", "ratio unit", "exact")
    op("Cast", "ratio", "integer", to=7)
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
    op("Squeeze", "axes", "implicit")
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
    op("Transpose", "x", "reversed")
    op("ConstantOfShape", "dims", "zeros")
    op("Transpose", "x", "transposed", perm=[1, 0])
    op("Concat", "x x", "joined", axis=-1)
    op("Split", "x sizes", "first second", axis=1)
    op("Slice", "x starts ends axes", "sliced")
    op("Slice", "x starts ends axes starts", "defaultslice")
    op("Reshape", "transposed dims", "restored", allowzero=0)
    op("Unsqueeze", "x axes", "left")
    op("MatMul", "left transposed", "matrix")
    op("Softmax", "matrix", "scores", axis=2)
    op("LayerNormalization", "x scale", "unbiased")
    op("Unsqueeze", "scale axes", "rowscale")
    op("Unsqueeze", "bias axes", "rowbias")
    op("LayerNormalization", "x rowscale rowbias", "rowparams", stash_type=1)
    op("LayerNormalization", "x scale bias", "normalized", axis=1, epsilon=1e-5)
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
        for node in model.graph.node:
            if node.output[0] == "defaultslice":
                node.input[3] = ""
            if node.output[0] == "unbiased":
                node.input.append("")
                node.output.extend(["", ""])
        onnx.checker.check_model(model)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            onnx.save(model, root / "test.onnx")
            (root / "go.mod").write_text("module example.org/client\n\ngo 1.27.0\n")
            subprocess.run(["go", "run", "./cmd/onnx2go", "generate", root / "test.onnx",
                            "--aot", "--output", root / "net"], cwd=ROOT, check=True)
            for op in ("add", "mul", "erf", "finite", "layerNormalization"):
                self.assertTrue((root / "net" / (op + "_amd64.go")).is_file(), op)
            (root / "net/broadcast_amd64_test.go").write_text('''//go:build goexperiment.simd && amd64.v4

package net
import ("slices";"testing")
func TestBroadcastBlocks(t *testing.T){
 for _,n:=range []int{17,16,31,32,129}{
  for _,shape:=range [][2][]int{
   {{2,1,n},{1,2,n}},{{2,2,n},{n}},{{1,n},{2,2,n}},{{2,1,2,n},{1,2,2,n}},
  }{
   x,y:=allocate[float32](shape[0]),allocate[float32](shape[1])
   for i:=range x.Data{x.Data[i]=float32(i+1)}
   for i:=range y.Data{y.Data[i]=float32(3-i)}
   for _,product:=range []bool{false,true}{
    op:=flatSum[float32]
    fn:=func(a,b float32)float32{return a+b}
    if product{op=flatProduct[float32];fn=func(a,b float32)float32{return a*b}}
    want:=binaryOp(x,y,fn)
    var ws workspace
    data:=make([]float32,len(want.Data))
    for i:=range data{data[i]=91}
    ws.free=map[int][][]float32{len(data):{data}}
    ws.retained=len(data)
    got,ok:=op(x,y,&ws)
    if !ok||!slices.Equal(got.Shape,want.Shape)||!slices.Equal(got.Data,want.Data){t.Fatal(n,shape,product)}
    if len(data)>=minBufferSize && &got.Data[0]!=&data[0]{t.Fatal("reuse")}
   }
  }
 }
 x,y:=allocate[int64]([]int{2,1,17}),allocate[int64]([]int{1,2,17})
 if _,ok:=flatSum(x,y);ok{t.Fatal("integer sum")}
 if _,ok:=flatProduct(x,y);ok{t.Fatal("integer product")}
 defer func(){if _,ok:=recover().(invalid);!ok{t.Fatal("invalid broadcast")}}()
 mul(allocate[float32]([]int{2,17}),allocate[float32]([]int{3,17}))
}
''')
            (root / "net/limits_test.go").write_text('''package net
import ("math";"runtime";"testing")
func TestFlatMath(t *testing.T){
 for _,n:=range []int{1,15,16,17,32,63,97,1025}{
  x:=allocate[float32]([]int{1,n})
  y:=allocate[float32]([]int{n})
  for i:=range x.Data{x.Data[i]=float32(i%109-54)/13;y.Data[i]=float32(i+1)/3}
  for _,z:=range []Tensor{y,{nil,[]float32{.125}}}{
   sum,prod:=add(x,z),mul(z,x)
   for i,v:=range x.Data{
    w:=z.Data[i%len(z.Data)]
    if sum.Data[i]!=v+w||prod.Data[i]!=v*w{t.Fatal(n,i)}
   }
  }
  e:=erf(x)
  for i,v:=range x.Data{
   if math.Abs(float64(e.Data[i])-math.Erf(float64(v)))>1e-6{t.Fatal(n,i,v,e.Data[i])}
  }
  for j:=range x.Data{
   for _,bad:=range []float64{math.Inf(1),math.Inf(-1),math.NaN()}{
    x.Data[j]=float32(bad)
    if finite(x)==nil{t.Fatal(n,j,bad)}
   }
   x.Data[j]=-math.MaxFloat32
  }
  if finite(x)!=nil{t.Fatal(n)}
 }
}
func TestTransposeRuns(t *testing.T){
 x:=allocate[int64]([]int{2,3,4,5})
 for i:=range x.Data{x.Data[i]=int64(i)}
 for _,c:=range []struct{p []int64; n int}{
  {[]int64{0,2,1,3},5},{[]int64{0,1,3,2},1},{[]int64{0,1,2,3},120},
  {[]int64{1,0,2,3},20},{[]int64{2,0,1,3},5},{[]int64{3,0,1,2},1},
 }{
  y:=transpose(x,c.p)
  if got:=size(x.Shape[transposeAxes(c.p):]);got!=c.n{t.Fatal(got,c)}
  for i,v:=range y.Data{
   index,q:=0,i
   for j:=len(c.p)-1;j>=0;j--{
    index+=q%y.Shape[j]*size(x.Shape[c.p[j]+1:])
    q/=y.Shape[j]
   }
   if v!=int64(index){t.Fatal(c,i,v,index)}
  }
 }
}
func TestBroadcastRuns(t *testing.T){
 for _,c:=range []struct{a,b []int;n int}{
  {[]int{2,1,4,5},[]int{3,4,5},20},
  {[]int{2,3,4},[]int{3,1},1},
  {[]int{2,3,4},[]int{4},4},
  {[]int{2,3,4},[]int{1,2,3,4},24},
  {nil,[]int{2,3,4},1},
 }{
  if got:=commonRun(c.a,c.b);got!=c.n{t.Fatal(got,c)}
  x,y:=allocate[float32](c.a),allocate[float32](c.b)
  for i:=range x.Data{x.Data[i]=float32(i+1)}
  for i:=range y.Data{y.Data[i]=float32(i+2)}
  for _,z:=range []Tensor{sub(x,y),neg(sub(y,x))}{
   for i,v:=range z.Data{
    want:=x.Data[offset(i,z.Shape,c.a)]-y.Data[offset(i,z.Shape,c.b)]
    if v!=want{t.Fatal(c,i,v,want)}
   }
  }
 }
}
func TestVarianceRounding(t *testing.T){
 row:=make([]float32,16)
 row[0],row[8]=0x1p-30,1+0x1p-12
 squares,n:=squaredDeviations(row,0)
 d:=float64(row[8])
 want:=float32(math.FMA(d,d,0x1p-60))
 if n!=0&&(n!=16||squares[0]!=want){t.Fatal(n,squares[0],want)}
}
func TestNormalization(t *testing.T){
 for _,n:=range []int{1,7,8,15,16,17,31,32,4095,4096,4097,4112}{
  x:=allocate[float32]([]int{2,n})
  scale:=allocate[float32]([]int{n})
  bias:=allocate[float32]([]int{n})
  for i:=range n{
   x.Data[i]=float32(i%113-51)/19
   x.Data[i+n]=float32(1-2*(i%2))*2e19
   scale.Data[i]=float32(i%13-6)/7
   bias.Data[i]=float32(i%5-2)/3
  }
  for _,b:=range []Tensor{bias,{}, {[]int{2,1},[]float32{.3,-.2}}}{
   got:=layerNormalization(x,scale,b,-1,1e-5)
   for r:=range 2{
    row:=x.Data[r*n:][:n]
    var sum float64
    for _,v:=range row{sum+=float64(v)}
    mean:=float32(sum/float64(n))
    var lanes [8]float32
    var sq float64
    for j,v:=range row{
     delta:=float64(v-mean)
     lanes[j%8]=float32(math.FMA(delta,delta,float64(lanes[j%8])))
     d:=float64(v)-float64(mean)
     sq+=d*d
    }
    a:=(lanes[0]+lanes[4])+(lanes[2]+lanes[6])
    c:=(lanes[1]+lanes[5])+(lanes[3]+lanes[7])
    variance:=(a+c)/float32(n)+1e-5
    inv:=1/float32(math.Sqrt(float64(variance)))
    var center,moment float32
    for j,v:=range row{
     delta:=v-center
     center+=float32(delta/float32(j+1))
     moment=delta*(v-center)+moment
    }
    deviation:=float32(math.Sqrt(float64(float32(moment/float32(n))+1e-5)))
    ordered:=runtime.GOARCH=="arm64"&&n<=4096&&deviation<=math.MaxFloat32&&(b.Data==nil||len(b.Shape)==1)
    for j,v:=range row{
     z:=(v-mean)*inv
     if n>4096||math.IsInf(float64(variance),0){
      z=float32((float64(v)-float64(mean))*(1/math.Sqrt(sq/float64(n)+float64(float32(1e-5)))))
     }
     want:=float32(z*scale.Data[j])
     if len(b.Shape)==1{want+=b.Data[j]}else if b.Data!=nil{want+=b.Data[r]}
     if ordered{
      want=float32((v-center)/deviation)*scale.Data[j]
      if b.Data!=nil{want=float32((v-center)/deviation)*scale.Data[j]+b.Data[j]}
     }
     if got.Data[r*n+j]!=want{t.Fatal(n,r,j,got.Data[r*n+j],want)}
    }
   }
  }
 }
}
func TestLimits(t *testing.T){
 left:=Tensor{[]int{1,258},make([]float32,258)}
 copy(left.Data[255:],[]float32{1e10,-1e10,1})
 for _,cols:=range []int{1,16,768}{
  right:=Tensor{[]int{258,cols},make([]float32,258*cols)}
  for i:=range right.Data{right.Data[i]=1}
  for _,v:=range matMul(left,right).Data{if v!=0{t.Fatalf("changed block rounding: %v",v)}}
 }
 if floatCount!=8{t.Errorf("FP32 elements: %d",floatCount)}
 copy(left.Data[255:],[]float32{-2e38,2e38,2e38})
 ones:=Tensor{[]int{258,1},make([]float32,258)}
 for i:=range ones.Data{ones.Data[i]=1}
 if v:=matMul(left,ones).Data[0];v!=2e38{t.Errorf("partial overflow: %v",v)}
 const n=1<<20
 v:=Tensor{[]int{n},make([]float32,n)}
 w:=Tensor{[]int{n},make([]float32,n)}
 for i:=range n{v.Data[i]=float32(1-2*(i%2))*.1;w.Data[i]=1}
 y0:=layerNormalization(v,w,Tensor{[]int{n},make([]float32,n)},-1,1e-5)
 if math.Abs(float64(y0.Data[0])-.99950037)>1e-5{t.Errorf("wide variance: %v",y0.Data[0])}
 for i:=range v.Data{v.Data[i]=1e8+float32(8*(i%2))}
 centered:=layerNormalization(v,w,Tensor{},-1,1e-5)
 if centered.Data[0]!=0||math.Abs(float64(centered.Data[1])-math.Sqrt2)>1e-5{t.Fatal(centered.Data[:2])}
 wide:=make([]float32,65536)
 for i:=16;i<len(wide);i++{wide[i]=-17}
 var total float64
 for _,x:=range softmax(Tensor{[]int{len(wide)},wide},-1).Data{total+=float64(x)}
 if math.Abs(total-1)>1e-6{t.Errorf("softmax sum: %v",total)}
 x:=Tensor{[]int{1,4},[]float32{1e19,-1e19,1e19,-1e19}}
 scale:=Tensor{[]int{4},[]float32{1,1,1,1}}
 bias:=Tensor{[]int{4},make([]float32,4)}
 z:=layerNormalization(x,scale,bias,-1,1e-5)
 if z.Data[0]!=1 || z.Data[1]!=-1 {t.Errorf("variance overflow: %v",z)}
 y:=softmax(Tensor{[]int{3},[]float32{0,-87.1,-90}},-1)
 for i,v:=range []float32{0,-87.1,-90}{
  if y.Data[i]!=float32(math.Exp(float64(v))){t.Errorf("underflow: %v",y)}
 }
}
''')
            self.check_kernels(root)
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

    def check_kernels(self, root):
        subprocess.run(["go", "test", "./net"], cwd=root, check=True,
                       env=dict(os.environ, GOWORK="off", GOFLAGS="-buildvcs=false"))
        env = dict(os.environ, GOWORK="off", CGO_ENABLED="0", GOFLAGS="-buildvcs=false",
                   GOOS="linux", GOARCH="amd64", GOAMD64="v4", GOEXPERIMENT="simd")
        subprocess.run(["go", "test", "-c", "-o", "tensor.test", "./net"],
                       cwd=root, check=True, env=env)
        info = Path("/proc/cpuinfo")
        flags = {"avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl"}
        if info.exists() and flags.issubset(info.read_text().split()):
            subprocess.run(["./tensor.test"], cwd=root, check=True)

    def test_private_erf_scale(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            net = root / "net"
            (root / "go.mod").write_text("module example.org/client\n\ngo 1.27.0\n")
            nodes = [h.make_node("Div", ["x", "scale"], ["q"]),
                     h.make_node("Erf", ["q"], ["e"]),
                     h.make_node("Neg", ["e"], ["y"])]
            graph = h.make_graph(nodes, "test", [h.make_tensor_value_info("x", 1, ["n"])],
                                 [h.make_tensor_value_info("y", 1, ["n"])],
                                 [h.make_tensor("scale", 1, [], [np.sqrt(2)])])
            model = h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=9)
            onnx.checker.check_model(model)
            onnx.save(model, root / "test.onnx")
            subprocess.run(["go", "run", "./cmd/onnx2go", "generate", root / "test.onnx",
                            "--aot", "--output", net], cwd=ROOT, check=True)
            for name in ("binary", "broadcast", "mul", "div", "layerNormalization_amd64"):
                self.assertFalse((net / (name + ".go")).exists(), name)
            self.assertTrue((net / "divForErf_amd64.go").exists())
            (net / "scale_test.go").write_text('''package net
import ("math";"testing")
func TestScale(t *testing.T){
 d:=Tensor{nil,[]float32{math.Sqrt2}}
 for _,n:=range []int{1,15,16,17,63,4097}{
  x:=allocate[float32]([]int{n})
  for i:=range n{x.Data[i]=float32(i-12)/7}
  y:=divForErf(x,d)
  for i,v:=range x.Data{
   if y.Data[i]!=v*(1/d.Data[0]){t.Fatal(n,i,v,y.Data[i])}
  }
 }
}
''')
            self.check_kernels(root)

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
                for op in ("add", "mul", "erf", "flat", "layerNormalization", "divForErf", "softmax"):
                    for suffix in ("_amd64.go", "_default.go"):
                        self.assertEqual((net / (op + suffix)).exists(), op == name.lower())
                self.assertEqual((net / "exponential.go").exists(), name in ("Erf", "Softmax"))
                if name == "Softmax":
                    (net / "softmax_test.go").write_text('''package net
import ("math";"runtime";"testing";"slices")
func TestSoftmaxRows(t *testing.T){
 for _,n:=range []int{1,15,16,17,20,31,32,33,255,256,257,258,4097,65536}{
  x:=allocate[float32]([]int{3,n})
  for i:=range n{
   x.Data[i]=float32(i%47-23)/17
   x.Data[n+i]=-float32(i%121)
   x.Data[2*n+i]=-math.MaxFloat32
  }
  x.Data[2*n]=math.MaxFloat32
  if n>=16{
   copy(x.Data[n+1:],[]float32{-87,math.Nextafter32(-87,0),math.Nextafter32(-87,-88),-87.1,-89,-100,-103})
  }
  y:=softmax(x,-1)
  for i:=0;i<len(x.Data);i+=n{
   row:=x.Data[i:i+n]
   peak:=slices.Max(row)
   var sums [16]float32
   var wide float64
   ref:=make([]float32,n)
   for j,v:=range row{
    ref[j]=exponential(v-peak,[4]float32{0x1.694p-10,0x1.125edcp-7,0x1.555b5ap-5,0x1.555450p-3})
    sums[j%16]+=ref[j]
    wide+=float64(ref[j])
   }
   for j:=range 8{sums[j]+=sums[j+8]}
   for stride:=1;stride<8;stride*=2{
    for j:=0;j<8;j+=2*stride{sums[j]+=sums[j+stride]}
   }
   total:=sums[0]
   if n>256{total=float32(wide)}
   if runtime.GOARCH=="arm64"&&n<=4096{
    var lanes [4]float32
    for j,v:=range ref[:n&^3]{lanes[j%4]+=v}
    total=(lanes[0]+lanes[1])+(lanes[2]+lanes[3])
    for _,v:=range ref[n&^3:]{total+=v}
   }
   for j,v:=range ref{if y.Data[i+j]!=v*(1/total){t.Fatal(n,i,j,y.Data[i+j],v*(1/total))}}
  }
 }
}
''')
                    self.check_kernels(root)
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

    def test_erf_rounding(self):
        for mode in ("continuous", "public", "shared", "cast", "equal", "sqrt", "denominator", "duplicate"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "go.mod").write_text("module example.org/client\n\ngo 1.27.0\n")
                nodes = [h.make_node("Div", ["x", "scale"], ["q"]),
                         h.make_node("Erf", ["q"], ["e"]),
                         h.make_node("Mul", ["e", "x"], ["y"])]
                outputs = [h.make_tensor_value_info("y", 1, [4])]
                if mode == "public":
                    outputs.append(h.make_tensor_value_info("q", 1, [4]))
                elif mode == "shared":
                    nodes.append(h.make_node("Add", ["q", "x"], ["z"]))
                    outputs.append(h.make_tensor_value_info("z", 1, [4]))
                elif mode == "cast":
                    nodes.append(h.make_node("Cast", ["y"], ["z"], to=7))
                    outputs.append(h.make_tensor_value_info("z", 7, [4]))
                elif mode == "equal":
                    nodes.append(h.make_node("Equal", ["y", "x"], ["z"]))
                    outputs.append(h.make_tensor_value_info("z", 9, [4]))
                elif mode == "duplicate":
                    nodes.append(h.make_node("Div", ["x", "scale"], ["q2"]))
                    nodes.append(h.make_node("Erf", ["q2"], ["z"]))
                    outputs.append(h.make_tensor_value_info("z", 1, [4]))
                elif mode == "sqrt":
                    nodes.append(h.make_node("Sqrt", ["y"], ["z"]))
                    outputs.append(h.make_tensor_value_info("z", 1, [4]))
                elif mode == "denominator":
                    nodes.append(h.make_node("Div", ["x", "y"], ["z"]))
                    outputs.append(h.make_tensor_value_info("z", 1, [4]))
                scale = h.make_tensor("scale", 1, [], [np.sqrt(2)])
                graph = h.make_graph(nodes, "test", [h.make_tensor_value_info("x", 1, [4])],
                                     outputs, [scale])
                model = h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=9)
                onnx.checker.check_model(model)
                onnx.save(model, root / "test.onnx")
                subprocess.run(["go", "run", "./cmd/onnx2go", "generate", root / "test.onnx",
                                "--aot", "--output", root / "net"], cwd=ROOT, check=True)
                code = (root / "net/model.go").read_text()
                self.assertEqual(":= divForErf(" in code, mode == "continuous")
                self.assertEqual(":= div(" in code, mode != "continuous")
                self.assertEqual(code.count(":= erf("), 2 if mode == "duplicate" else 1)
                data = np.array([.03, -1.5, .3, 41], dtype="<f4")
                session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
                expected = session.run(None, {"x": data})
                src = '''package main
import ("context";"encoding/binary";"os";"example.org/client/net")
func main(){
 p,err:=net.Load("net/weights.bin");if err!=nil{panic(err)}
 out,err:=p.Run(context.Background(),net.Input{X:net.Tensor{Shape:[]int{4},Data:[]float32{.03,-1.5,.3,41}}})
 if err!=nil{panic(err)}
'''
                for value in outputs:
                    src += f"if err:=binary.Write(os.Stdout,binary.LittleEndian,out.{value.name.upper()}.Data);err!=nil{{panic(err)}}\n"
                (root / "main.go").write_text(src + "}\n")
                raw = subprocess.check_output(["go", "run", "."], cwd=root,
                                              env=dict(os.environ, GOWORK="off", GOFLAGS="-buildvcs=false"))
                for ref in expected:
                    actual = np.frombuffer(raw[:ref.nbytes], ref.dtype)
                    if ref.dtype == np.float32:
                        np.testing.assert_allclose(actual, ref, rtol=1e-5, atol=1e-6)
                    else:
                        np.testing.assert_array_equal(actual, ref)
                    raw = raw[ref.nbytes:]
                self.assertFalse(raw)

    def test_dynamic_broadcast_contraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            x, y = [h.make_tensor_value_info(name, 1, ["B", name]) for name in ("x", "y")]
            z = h.make_tensor_value_info("z", 1, ["B", 1])
            w = h.make_tensor("w", 1, [4, 1], [1, 2, 3, 4])
            nodes = [h.make_node("Add", ["x", "y"], ["a"]),
                     h.make_node("MatMul", ["a", "w"], ["z"])]
            model = h.make_model(h.make_graph(nodes, "test", [x, y], [z], [w]),
                                 opset_imports=[h.make_opsetid("", 18)], ir_version=9)
            onnx.save(model, root / "test.onnx")
            subprocess.run(["go", "run", "./cmd/onnx2go", "generate", root / "test.onnx",
                            "--aot", "--output", root / "net"], cwd=ROOT, check=True)
            (root / "net/dynamic_test.go").write_text('''package net
import ("context";"testing")
func TestDynamic(t *testing.T){
 p,err:=Load("weights.bin");if err!=nil{t.Fatal(err)}
 in:=Input{X:Tensor{[]int{1,1},[]float32{1}},Y:Tensor{[]int{1,4},[]float32{1,1,1,1}}}
 out,err:=p.Run(context.Background(),in)
 if err!=nil||out.Z.Data[0]!=20{t.Fatal(out,err)}
 in.Y=in.X
 if _,err:=p.Run(context.Background(),in);err==nil{t.Fatal("accepted incompatible contraction")}
}''')
            subprocess.run(["go", "test", "."], cwd=root / "net", check=True,
                           env=dict(os.environ, GOWORK="off", GOFLAGS="-buildvcs=false"))

    def test_invalid_static_product(self):
        for left, right in (([], [4, 6]), ([2, 3, 4], [5, 4, 6])):
            with self.subTest(shape=left), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "test.onnx"
                x, y, z = [h.make_tensor_value_info(k, 1, shape)
                           for k, shape in (("x", left), ("y", right), ("z", [2, 3, 6]))]
                graph = h.make_graph([h.make_node("MatMul", ["x", "y"], ["z"])], "invalid", [x, y], [z])
                onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 18)]), path)
                result = subprocess.run(["go", "run", "./cmd/onnx2go", "generate", path,
                                         "--aot", "--output", Path(tmp) / "net"], cwd=ROOT,
                                        capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse((Path(tmp) / "net").exists())
