import hashlib
import sys
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnx

from graph import Linear, analyze

OUT = Path("out")


def publish(stage):
    files = sorted((stage / OUT).iterdir()) + sorted(stage.glob("*.go"))
    OUT.mkdir(exist_ok=True)
    backups = stage / "backups"
    backups.mkdir()
    installed = []
    try:
        for src in files:
            dst = src.relative_to(stage)
            backup = backups / src.name
            if dst.exists() or dst.is_symlink():
                backup.hardlink_to(dst)
            src.replace(dst)
            installed.append((dst, src, backup))
    except OSError:
        for dst, src, backup in reversed(installed):
            if backup.exists() or backup.is_symlink():
                backup.replace(dst)
            else:
                dst.replace(src)
        raise


def tiled_kernel(name, k, n, lanes, residual):
    height, width = 4, 16
    unroll = lanes // 8
    vec = f"Float32x{lanes}"
    stride = width
    code = [f"func {name}(x,w,r,y []float32) {{",
            f"for j:=0;j<{n};j+={width} {{",
            f"panel:=(*[{k*width}]float32)(w[j*{k}:])",
            f"for i:=0;i<len(x)/{k};i+={height} {{"]
    for a in range(height):
        code.append(f"row{a}:=(*[{k}]float32)(x[(i+{a})*{k}:])")
    blocks = range(width // lanes)
    accum = [(a, b) for a in range(height) for b in blocks]
    for a, b in accum:
        code.append(f"var c{a}_{b} archsimd.{vec}")
    code.append(f"for p:=0;p<{k};p+={unroll} {{")
    for u in range(unroll):
        code.append("{")
        for b in blocks:
            idx = f"p*{stride}+{u*stride+b*lanes}"
            code.append(f"w{b}:=archsimd.Load{vec}Array((*[{lanes}]float32)(panel[{idx}:]))")
        for a in range(height):
            code.append(f"x{a}:=archsimd.Broadcast{vec}(row{a}[p+{u}])")
            for b in blocks:
                code.append(f"c{a}_{b}=x{a}.MulAdd(w{b},c{a}_{b})")
        code.append("}")
    code.append("}")
    for a, b in accum:
        idx = f"(i+{a})*{n}+j+{b*lanes}"
        value = f"c{a}_{b}"
        if residual:
            value += f".Add(archsimd.Load{vec}(r[{idx}:]))"
        code.append(f"{value}.Store(y[{idx}:])")
    code.extend(["}", "}", "}"])
    return "\n".join(code)


def attention(lanes, width, head):
    code = ["func vectorAV(src,scores,dst []float32){"]
    offsets = range(0, head, lanes)
    for j in offsets:
        code.append(f"var v{j} vector")
    code.append("for i,a:=range scores { x:=splat(a)")
    for j in offsets:
        code.append(f"v{j}=x.MulAdd(loadVec(src[i*{3*width}+{2*width}+{j}:]),v{j})")
    code.append("}")
    for j in offsets:
        code.append(f"v{j}.Store(dst[{j}:])")
    code.append("}")
    return "\n".join(code)


def kernels(arch, ir):
    target = "amd64.v3 && !amd64.v4" if arch == "v3" else "amd64.v4"
    lanes = 8 if arch == "v3" else 16
    prefix = f"""//go:build goexperiment.simd && {target} && {tag(ir)}

package main
import "simd/archsimd"
const lanes={lanes}
type vector = archsimd.Float32x{lanes}
func loadVec(x []float32)vector{{return archsimd.LoadFloat32x{lanes}(x)}}
func splat(x float32)vector{{return archsimd.BroadcastFloat32x{lanes}(x)}}
func nearest(x vector)vector{{return x.{"Round()" if arch == "v3" else "RoundScaled(0)"}}}
func pow2(n vector) vector{{return n.Add(splat(127)).ConvertToInt32().ShiftAllLeft(23).AsFloat32x{lanes}()}}
"""
    parts = [prefix, attention(lanes, ir.width, ir.width // ir.heads)]
    first = ir.layers[0]
    ops = dict(qkv=first.qkv, proj=first.proj, wi=first.wi, wo=first.wo)
    if ir.classifier:
        ops["dense"] = ir.classifier[1]
    for name, op in ops.items():
        residual = name in ("wo", "proj") and not op.biases
        parts.append(tiled_kernel(name, *op.shape, lanes, residual))
    return "\n".join(parts)


def tag(ir):
    return "e5" if ir.embedding_only else "!e5"


FINAL = """for i := range batch {
        norm(x[i*256:i*256+256], m.end, z[i*256:])
    }"""


DENSE = """dense(z[:(batch+3)/4*4*256], m.head, nil, y)"""


GELU = """for i := 0; i < batch*256; i += lanes {
        fastGelu(loadVec(y[i:])).Store(y[i:])
    }"""


CLASSIFY = """out := make([]float32, batch)
    for i := range out {
        var sum float32
        for j, v := range m.class {
            sum += v * z[i*256+j]
        }
        out[i] = sum + m.bias[0]
        if !finite(out[i]) {
            return nil, errors.New("nonfinite output")
        }
    }
    return out, ctx.Err()
"""


class Weights:
    def __init__(self, graph, out):
        self.tensors = {t.name: t for t in graph.initializer}
        self.out = out
        self.digest = hashlib.sha256()
        self.refs = {}

    def ref(self, keys, pack=False):
        if not keys:
            return "nil"
        if isinstance(keys, str):
            keys = (keys,)
        if (keys, pack) in self.refs:
            return self.refs[keys, pack]
        arrays = [onnx.numpy_helper.to_array(self.tensors[key]) for key in keys]
        data = arrays[0] if len(keys) == 1 else np.concatenate(arrays, axis=-1)
        if data.dtype != np.float32 or not np.isfinite(data).all():
            raise ValueError(f"expected finite FP32 weights: {keys}")
        if pack:
            k, n = data.shape
            data = data.reshape(k, n//16, 16).transpose(1, 0, 2)
        start = self.out.tell()//4
        raw = data.astype("<f4", copy=False).tobytes()
        self.out.write(raw)
        self.digest.update(raw)
        ref = f"w[{start}:{start+data.size}]"
        self.refs[keys, pack] = ref
        return ref

    def layer(self, layer):
        params = {}
        # Keep the original reranker binary layout.
        for key, op in (("pre", layer.attention_norm), ("q", layer.qkv), ("p", layer.proj),
                        ("scale", layer.ffn_norm), ("a", layer.wi), ("b", layer.wo)):
            if isinstance(op, Linear):
                params[key] = self.ref(op.weights, True)
                if op.biases:
                    params[key+"Bias"] = self.ref(op.biases)
            elif op:
                params[key] = self.ref(op[0])
                if len(op) == 2:
                    params[key+"Bias"] = self.ref(op[1])
        if layer.rotary:
            params["freq"] = self.ref(layer.rotary)
            params["local"] = str(layer.local).lower()
        return "{" + ",".join(f"{k}:{v}" for k, v in params.items()) + "}"


def plan(ir, graph, path):
    with path.open("wb") as out:
        weights = Weights(graph, out)
        for layer in ir.layers:
            if layer.rotary:
                weights.ref(layer.rotary)
        fields = [weights.ref(key) for key in (*ir.embedding, *ir.initial_norm)]
        for param in ir.classifier:
            fields.append(weights.ref(param.weights, True) if isinstance(param, Linear)
                          else weights.ref(param))
        layers = [weights.layer(layer) for layer in ir.layers]
        count = out.tell()//4
        vocab = weights.tensors[ir.embedding[0]].dims[0]
    tail = "return unit(meanPool(x, spans, mask,n))" if ir.embedding_only else "\n".join(
        (FINAL, DENSE, GELU, "norm(y[:batch*width],m.hn,z)", CLASSIFY))
    last = "false" if ir.embedding_only else "i==len(m.layers)-1"
    return f"""//go:build goexperiment.simd && amd64.v3 && {tag(ir)}

package main
import ("context";"errors")
const count = {count}
const checksum = "{weights.digest.hexdigest()}"
const width = {ir.width}
const headWidth = {ir.width // ir.heads}
const epsilon = {ir.epsilon}
const vocabulary = {vocab}

func bind(w []float32)*Model{{
return &Model{{{','.join(fields)},[]layer{{{','.join(layers)}}}}}
}}

func(m *Model)Run(ctx context.Context,s *Scratch,ids,mask []int64,n int)([]float32,error){{
    if n<1 || n>maxLength || len(ids)!=len(mask) || len(ids)==0 || len(ids)%n!=0 || len(ids)/n>maxBatch{{
        return nil,errors.New("invalid input shape")
    }}
    spans,total:=layout(mask,n)
    r:=(total+3)/4*4*width
    buf:=s.space(r)
    x,z,y,q,g:=buf[:r],buf[r:2*r],buf[2*r:3*r],buf[3*r:3*r+expansion*r],buf[3*r+expansion*r:]
    pos:=0
    for i,id:=range ids{{
        if id<0 || id>=vocabulary || mask[i]<0 || mask[i]>1{{return nil,errors.New("invalid token or mask")}}
        if i%n<spans[i/n]{{m.lookup(x[pos:pos+width],int(id),i%n);pos+=width}}
    }}
    m.normalize(x)
    for i:=range m.layers{{
        if err:=m.layers[i].apply(ctx,mask,n,spans,{last},x,z,y,q,g);err!=nil{{return nil,err}}
    }}
    if err:=ctx.Err();err!=nil{{return nil,err}}
    {"batch:=len(spans)" if ir.classifier else ""}
    {tail}
}}
"""


def generate(path):
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    model = onnx.load_from_string(raw)
    del raw
    ir = analyze(model)
    if ir.embedding_only:
        expected = "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665"
        prefix, binary = "e5_", "e5.bin"
    else:
        expected = "4d668ba88cd62107b6d8c0365313ac4d76030873a0ed99dcbfd5c1636f26ada8"
        prefix, binary = "", "model.bin"
    if digest != expected:
        raise ValueError("unsupported revision: graph attributes or weights differ")
    with tempfile.TemporaryDirectory(dir=".", prefix=".generate-") as tmp:
        stage = Path(tmp)
        (stage / OUT).mkdir()
        (stage / f"{prefix}plan_gen.go").write_text(plan(ir, model.graph, stage / OUT / binary))
        for arch in ("v3", "v4"):
            (stage / f"{prefix}{arch}_gen.go").write_text(kernels(arch, ir))
        subprocess.run(["gofmt", "-w", *stage.glob("*.go")], check=True)
        for src in (Path(__file__).parent / "internal/compiler/_runtime").glob("*.go"):
            (stage / f"{src.stem}_runtime_gen.go").write_bytes(src.read_bytes())
        publish(stage)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python generate.py MODEL")
    generate(sys.argv[1])
