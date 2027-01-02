import subprocess
import unittest

import numpy as np
from onnx import helper as h
import onnxruntime as ort

from compat import test_aot_fast_gelu as graphs
from compat import test_aot_mean_rows as means


def graph():
    value = h.make_tensor_value_info
    node = h.make_node

    def zero(name):
        return node("Constant", [], [name], value=h.make_tensor("", 7, [1], [0]))

    body = h.make_graph([
        node("Gather", ["starts", "i"], ["a"], axis=0),
        node("Gather", ["ends", "i"], ["b"], axis=0),
        zero("u"), node("Unsqueeze", ["a", "u"], ["lo"]),
        zero("hi_axis"), node("Unsqueeze", ["b", "hi_axis"], ["hi"]),
        node("Slice", ["ids", "lo", "hi", "axis"], ["row"]),
        node("Gather", ["table", "row"], ["matrix"], axis=0),
        node("ReduceMean", ["matrix"], ["row_mean"], axes=[0], keepdims=0),
        node("Cast", ["yes"], ["next"], to=9),
    ], "body", [value("i", 7, []), value("cond", 9, [])],
        [value("next", 9, []), value("row_mean", 1, ["width"])])
    return h.make_graph([
        zero("axis"),
        node("Constant", [], ["yes"], value=h.make_tensor("", 9, [], [True])),
        node("Loop", ["trip", "yes"], ["out"], body=body),
    ], "scan", [value("trip", 7, []), value("starts", 7, ["s"]), value("ends", 7, ["e"]),
                value("ids", 7, ["n"]), value("table", 1, ["rows", "width"])],
        [value("out", 1, ["batch", "width"])])


class TestLoop(unittest.TestCase):
    setUpClass = classmethod(graphs.TestFastGelu.setUpClass.__func__)
    generate = graphs.TestFastGelu.generate
    run_model = means.TestMeanRows.run_model

    def build(self, g):
        root = self.generate(g, (("", 14),))
        (root / "main.go").write_bytes((graphs.ROOT / "compat/main.go.txt").read_bytes())
        return root

    def test_reject(self):
        for version in (11, 17, 18):
            self.generate(graph(), (("", version),), True)
        for mutate in [
            lambda g, l, b, n: l.input.pop(),
            lambda g, l, b, n: l.output.append("extra"),
            lambda g, l, b, n: b.output.pop(),
            lambda g, l, b, n: b.input[1].ClearField("type"),
            lambda g, l, b, n: b.output[1].type.tensor_type.ClearField("shape"),
            lambda g, l, b, n: setattr(b.input[0].type.tensor_type, "elem_type", 1),
            lambda g, l, b, n: b.initializer.append(h.make_tensor("w", 7, [], [0])),
            lambda g, l, b, n: n[6].input.pop(),
            lambda g, l, b, n: n[8].output.pop(),
            lambda g, l, b, n: n[1].output.__setitem__(0, "a"),
            lambda g, l, b, n: n[0].input.__setitem__(0, "hi_axis"),
            lambda g, l, b, n: setattr(n[8].attribute[0], "type", 2),
            lambda g, l, b, n: setattr(n[5], "op_type", "Loop"),
            lambda g, l, b, n: setattr(g.input[3].type.tensor_type, "elem_type", 1),
            lambda g, l, b, n: n[0].input.__setitem__(0, "unknown"),
            lambda g, l, b, n: n[0].input.__setitem__(0, "out"),
            lambda g, l, b, n: n[0].output.__setitem__(0, "ids"),
            lambda g, l, b, n: setattr(n[3], "domain", "other"),
            lambda g, l, b, n: n[8].attribute.append(h.make_attribute("other", 0)),
            lambda g, l, b, n: n[9].input.__setitem__(0, "cond"),
            lambda g, l, b, n: g.node[1].attribute[0].t.int32_data.__setitem__(0, 0),
            lambda g, l, b, n: n[4].attribute[0].t.dims.pop(),
            lambda g, l, b, n: n[2].attribute[0].t.int64_data.__setitem__(0, 1),
            lambda g, l, b, n: n[2].attribute[0].t.string_data.append(b""),
            lambda g, l, b, n: setattr(g.node[0].attribute[0].t, "raw_data", bytes(8)),
            lambda g, l, b, n: setattr(g.node[0].attribute[0].t, "data_type", 6),
        ]:
            g = graph()
            loop = g.node[-1]
            body = loop.attribute[0].g
            mutate(g, loop, body, body.node)
            self.generate(g, (("", 14),), True)

    def test_intervals(self):
        root = self.build(graph())
        session = ort.InferenceSession(str(root / "input.onnx"), providers=["CPUExecutionProvider"])
        for starts, ends in [([0, 3], [2, 5]), ([1, 0, 1, 5], [4, 2, 4]), ([4], [5])]:
            args = [np.array(a, np.int64) for a in (len(ends), starts, ends, [-4, 0, 3, -1, 2])]
            args.append(np.arange(12, dtype=np.float32).reshape(4, 3))
            actual, = self.run_model(root, *args)
            expected, = session.run(None, {v.name: a for v, a in zip(session.get_inputs(), args, strict=True)})
            np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4, equal_nan=False)

    def test_bounds(self):
        root = self.build(graph())
        for args in [(0, [0], [1], [0]), (2**63-1, [0], [1], [0]), (2, [0], [1, 1], [0]),
                     (2, [0, 0], [1], [0]), (1, [-1], [1], [0]), (1, [0], [2], [0]),
                     (1, [0], [0], [0]), (1, [1], [0], [0]), (1, [0], [1], [-5]), (1, [0], [1], [4])]:
            self.run_model(root, *map(np.asarray, args), np.ones((4, 3)), reject=True)
        self.run_model(root, np.array(32769), np.zeros(32769, np.int64), np.ones(32769, np.int64),
                       np.array([0]), np.ones((1, 32768), np.float32), reject=True)
        g = graph()
        g.node[-1].attribute[0].g.output[1].type.tensor_type.shape.dim[0].dim_value = 2
        self.run_model(self.build(g), *map(np.asarray, (1, [0], [1], [0])), np.ones((4, 3)), reject=True)

    def test_ownership(self):
        root = self.build(graph())
        (root / "loop_test.go").write_text(r'''
package main
import (
    "context"
    "math"
    "slices"
    "testing"
    "example.org/probe/model"
)
type cancel struct { context.Context; left int }
func (c *cancel) Err() error {
    c.left--
    if c.left <= 0 { return context.Canceled }
    return nil
}
func TestOwnership(t *testing.T) {
    p,err:=model.Load("model/weights.bin")
    if err!=nil { t.Fatal(err) }
    vec:=func(v ...int64) model.IntTensor { return model.IntTensor{Shape:[]int{len(v)},Data:v} }
    x:=model.Input{Trip:model.IntTensor{Data:[]int64{3}},Starts:vec(0,0,0),Ends:vec(2,2,2),Ids:vec(0,0),
        Table:model.Tensor{Shape:[]int{1,1},Data:[]float32{5}}}
    ctx:=context.Background()
    y,err:=p.Run(ctx,x)
    if err!=nil { t.Fatal(err) }
    if _,err=p.Run(&cancel{ctx,4},x);err!=context.Canceled {t.Fatal(err)}
    for _,tc:=range []struct{name string; ids,width,stop int}{
        {"many IDs",16,1,10},
        {"wide sum",1,16385,8},
        {"wide division",1,16385,12},
    }{
        t.Run(tc.name,func(t *testing.T){
            one:=model.Input{Trip:model.IntTensor{Data:[]int64{1}},Starts:vec(0),Ends:vec(int64(tc.ids)),
                Ids:vec(make([]int64,tc.ids)...),Table:model.Tensor{Shape:[]int{1,tc.width},Data:make([]float32,tc.width)}}
            for j:=range one.Table.Data { one.Table.Data[j]=float32(j+1) }
            want:=slices.Clone(one.Table.Data)
            if tc.name=="wide sum" {
                one.Ids=vec(0,1)
                one.Ends=vec(2)
            }
            got,err:=p.Run(&cancel{ctx,tc.stop},one)
            if err!=context.Canceled||got.Out.Data!=nil||got.Out.Shape!=nil {t.Errorf("cancel: %v",err)}
            if !slices.Equal(one.Table.Data,want)||y.Out.Data[2]!=5 {t.Fatal("modified data")}
            one.Ends=vec(int64(tc.ids))
            again,err:=p.Run(ctx,one)
            if err!=nil||!slices.Equal(again.Out.Data,want){t.Fatal("retry",err)}
        })
    }
    x.Table.Data[0]=math.MaxFloat32
    if _,err=p.Run(ctx,x);err==nil {t.Fatal("overflow")}
    x.Table.Data[0]=7
    z,err:=p.Run(ctx,x)
    if err!=nil||z.Out.Data[2]!=7||y.Out.Data[0]!=5||x.Table.Data[0]!=7 {t.Fatal(err)}
}
''')
        subprocess.run(["go", "test", "."], cwd=root, check=True)

    def test_fusion(self):
        g = graph()
        norm = graphs.fused_graph()
        g.initializer.extend(norm.initializer)
        for node in reversed(norm.node[1:]):
            if node.input[0] == "a":
                node.input[0] = "table"
            g.node.insert(0, node)
        g.node[-1].attribute[0].g.node[7].input[0] = "y"
        root = self.build(g)
        self.assertTrue((root / "model/fusedLayerNorm.go").exists())
        session = ort.InferenceSession(str(root / "input.onnx"), providers=["CPUExecutionProvider"])
        args = [np.array(v, np.int64) for v in (2, [0, 2], [2, 3], [2, 0, 1])]
        args.append(np.array([[1, 2, 3], [9, 8, 7], [2, 1, 4]], np.float32))
        actual, = self.run_model(root, *args)
        expected, = session.run(None, {v.name: a for v, a in zip(session.get_inputs(), args, strict=True)})
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4, equal_nan=False)
