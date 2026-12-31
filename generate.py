import hashlib
import sys
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnx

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


def tiled_kernel(name, k, n, lanes):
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
        if name in ("wo", "proj"):
            value += f".Add(archsimd.Load{vec}(r[{idx}:]))"
        code.append(f"{value}.Store(y[{idx}:])")
    code.extend(["}", "}", "}"])
    return "\n".join(code)


def attention(lanes):
    code = ["func vectorAV(src,scores,dst []float32){"]
    offsets = range(0, 64, lanes)
    for j in offsets:
        code.append(f"var v{j} vector")
    code.append("for i,a:=range scores { x:=splat(a)")
    for j in offsets:
        code.append(f"v{j}=x.MulAdd(loadVec(src[i*768+512+{j}:]),v{j})")
    code.append("}")
    for j in offsets:
        code.append(f"v{j}.Store(dst[{j}:])")
    code.append("}")
    return "\n".join(code)


def kernels(arch):
    target = "amd64.v3 && !amd64.v4" if arch == "v3" else "amd64.v4"
    lanes = 8 if arch == "v3" else 16
    prefix = f"""//go:build goexperiment.simd && {target}

package main
import "simd/archsimd"
const lanes={lanes}
type vector = archsimd.Float32x{lanes}
func loadVec(x []float32)vector{{return archsimd.LoadFloat32x{lanes}(x)}}
func splat(x float32)vector{{return archsimd.BroadcastFloat32x{lanes}(x)}}
func nearest(x vector)vector{{return x.{"Round()" if arch == "v3" else "RoundScaled(0)"}}}
func pow2(n vector) vector{{return n.Add(splat(127)).ConvertToInt32().ShiftAllLeft(23).AsFloat32x{lanes}()}}
"""
    parts = [prefix, attention(lanes)]
    for name, k, n in [("qkv", 256, 768), ("proj", 256, 256), ("wi", 256, 2048),
                       ("wo", 1024, 256), ("dense", 256, 256)]:
        parts.append(tiled_kernel(name, k, n, lanes))
    return "\n".join(parts)


EMBED = """func (m *Model) Run(ctx context.Context, s *Scratch, ids, mask []int64, n int) ([]float32, error) {
    if n < 1 || n > 256 || len(ids) != len(mask) || len(ids) == 0 || len(ids)%n != 0 || len(ids) > 2560 {
        return nil, errors.New("shape")
    }
    batch := len(ids) / n
    spans,total:=layout(mask,n)
    r := (total + 3) / 4 * 4 * 256
    if cap(s.buf) < 15*r {
        s.buf = make([]float32, 15*r)
    }
    buf := s.buf[:15*r]
    clear(buf[:r])
    x, z, y, q, g := buf[:r], buf[r:2*r], buf[2*r:3*r], buf[3*r:11*r], buf[11*r:]
    pos:=0
    for i, id := range ids {
        if id < 0 || id >= 102400 || mask[i] < 0 || mask[i] > 1 {
            return nil, errors.New("token or mask")
        }
        if i%n<spans[i/n]{copy(x[pos:], m.embed[id*256:(id+1)*256]);pos+=256}
    }"""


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
}"""


def verify(graph):
    nodes = b"".join(n.SerializeToString(deterministic=True) for n in graph.node)
    if hashlib.sha256(nodes).hexdigest() != "bb6f1bcdcd5e37bb9bdfff738ec814ae3e38059301b8c11e6078b57533d7db53":
        raise ValueError("unsupported node, connection or attribute")


def execution(graph, residuals):
    steps = {0: EMBED, 3: "norm(x,m.start,x)", 818: FINAL, 820: DENSE,
             821: GELU, 824: "norm(y[:batch*256],m.hn,z)", 825: CLASSIFY}
    for i, node in enumerate(residuals):
        steps[node] = f"if err:=m.layers[{i}].apply(ctx,mask,n,spans,{str(i==len(residuals)-1).lower()},x,z,y,q,g);err!=nil{{return nil,err}}"
    return "\n".join(steps[i] for i in range(len(graph.node)) if i in steps)


def plan(graph, path):
    tensors = {t.name: t for t in graph.initializer}
    offset = 0
    digest = hashlib.sha256()

    def weight(index, arg=1):
        nonlocal offset
        node = graph.node[index]
        data = onnx.numpy_helper.to_array(tensors[node.input[arg]])
        if not np.isfinite(data).all():
            raise ValueError(node.name)
        if node.op_type == "MatMul":
            k, n = data.shape
            data = data.reshape(k, n//16, 16).transpose(1, 0, 2)
        raw = data.astype("<f4").tobytes()
        out.write(raw)
        digest.update(raw)
        start = offset
        offset += data.size
        return f"w[{start}:{offset}]"

    with path.open("wb") as out:
        rope = {i: weight(i, 0) for i in (27, 115)}
        producers = {v: i for i, node in enumerate(graph.node) for v in node.output}
        residuals = []
        fields = [weight(0, 0), weight(3), weight(818), weight(820), weight(824),
                  weight(825), weight(825, 2)]
        matrices = [i for i, n in enumerate(graph.node) if n.op_type == "MatMul" and n.input[1] in tensors]
        layers = []
        for i in range(10):
            q, p, a, b = matrices[4*i:4*i+4]
            mask, = [v for node in graph.node[q:p] for v in node.input
                     if v in (graph.node[92].output[0], graph.node[136].output[0])]
            local = mask == graph.node[136].output[0]
            stack = [p]
            seen = set()
            while stack:
                j = stack.pop()
                if j == q or j in seen or j in residuals or j in (92, 136):
                    continue
                seen.add(j)
                stack.extend(producers[v] for v in graph.node[j].input if v in producers)
            freq, = seen.intersection(rope)
            if graph.node[b+1].input[0] != graph.node[p+1].output[0]:
                raise ValueError("residual")
            residuals.append(b+1)
            args = [weight(q-7) if i else "nil", weight(q), weight(p), weight(a-1),
                    weight(a), weight(b), rope[freq], str(local).lower()]
            layers.append("{" + ",".join(args) + "}")
    return f"""//go:build goexperiment.simd && amd64.v3

package main
import ("context";"errors")
const count = {offset}
const checksum = "{digest.hexdigest()}"
func bind(w []float32)*Model{{
return &Model{{{','.join(fields)},[10]layer{{{','.join(layers)}}}}}
}}
{execution(graph, residuals)}
"""


def generate(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != "4d668ba88cd62107b6d8c0365313ac4d76030873a0ed99dcbfd5c1636f26ada8":
        raise ValueError("unsupported ONNX graph or weights")
    graph = onnx.load_from_string(raw).graph
    verify(graph)
    with tempfile.TemporaryDirectory(dir=".", prefix=".generate-") as tmp:
        stage = Path(tmp)
        (stage / "out").mkdir()
        (stage / "plan_gen.go").write_text(plan(graph, stage / "out/model.bin"))
        for arch in ("v3", "v4"):
            (stage / f"{arch}_gen.go").write_text(kernels(arch))
        subprocess.run(["gofmt", "-w", *stage.glob("*.go")], check=True)
        publish(stage)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python generate.py MODEL")
    generate(sys.argv[1])
