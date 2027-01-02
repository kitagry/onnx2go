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
                     (1, [-1], [-1], [0]), (1, [2], [2], [0]), (1, [1], [0], [0]), (1, [0], [1], [-5]), (1, [0], [1], [4])]:
            self.run_model(root, *map(np.asarray, args), np.ones((4, 3)), reject=True)
        self.run_model(root, np.array(1), np.array([0]), np.array([0]), np.array([], np.int64),
                       np.ones((1, 3)), reject=True)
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
        {"interval check",1,1,3},
        {"ID check",4097,1,5},
        {"before allocation",1,1,5},
        {"many IDs",16,1,16},
        {"wide sum",1,16385,11},
        {"wide division",1,16385,15},
    }{
        t.Run(tc.name,func(t *testing.T){
            one:=model.Input{Trip:model.IntTensor{Data:[]int64{1}},Starts:vec(0),Ends:vec(int64(tc.ids)),
                Ids:vec(make([]int64,tc.ids)...),Table:model.Tensor{Shape:[]int{1,tc.width},Data:make([]float32,tc.width)}}
            for j:=range one.Table.Data { one.Table.Data[j]=float32(j+1) }
            want:=slices.Clone(one.Table.Data)
            got,err:=p.Run(&cancel{ctx,tc.stop},one)
            if err!=context.Canceled||got.Out.Data!=nil||got.Out.Shape!=nil {t.Errorf("cancel: %v",err)}
            if !slices.Equal(one.Table.Data,want)||y.Out.Data[2]!=5 {t.Fatal("modified data")}
            counter:=&cancel{ctx,100000}
            again,err:=p.Run(counter,one)
            checks:=6+(tc.ids+4095)/4096+(tc.ids+1)*((tc.width+4095)/4096)
            if 100000-counter.left!=checks {t.Errorf("context checks: %d, want %d",100000-counter.left,checks)}
            if err!=nil||!slices.Equal(again.Out.Data,want){t.Fatal("retry",err)}
        })
    }
    empty:=x
    empty.Ends=vec(0,0,0)
    zeros,err:=p.Run(ctx,empty)
    if err!=nil||!slices.Equal(zeros.Out.Data,[]float32{0,0,0}) {t.Fatal("empty rows",err)}
    if part,err:=p.Run(&cancel{ctx,11},empty);err!=context.Canceled||part.Out.Data!=nil {t.Fatal("empty cancellation",err)}
    if y.Out.Data[0]!=5||empty.Ids.Data[0]!=0 {t.Fatal("modified input or output")}
    x.Table.Data[0]=math.MaxFloat32
    if _,err=p.Run(ctx,x);err==nil {t.Fatal("overflow")}
    x.Table.Data[0]=7
    z,err:=p.Run(ctx,x)
    if err!=nil||z.Out.Data[2]!=7||zeros.Out.Data[2]!=0||y.Out.Data[0]!=5||x.Table.Data[0]!=7 {t.Fatal(err)}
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

    def test_scan_width(self):
        for dim in (2, "rows", "fresh"):
            with self.subTest(dim=dim):
                g = graph()
                body = g.node[-1].attribute[0].g
                body.output[1].CopyFrom(h.make_tensor_value_info("row_mean", 1, [dim]))
                root = self.build(g)
                args = [np.array(v, np.int64) for v in (1, [0], [1], [2])]
                if dim != "fresh":
                    err = self.run_model(root, *args, np.ones((2, 3)), reject=True)
                    self.assertIn("Loop scan width mismatch", err)
                args[-1] = np.array([0])
                table = np.ones((2, 3 if dim == "fresh" else 2))
                out, = self.run_model(root, *args, table)
                np.testing.assert_array_equal(out, table[:1])

    def test_bind_width(self):
        g = graph()
        g.node[-1].attribute[0].g.output[1].CopyFrom(h.make_tensor_value_info("row_mean", 1, ["fresh"]))
        g.node.append(h.make_node("Neg", ["table"], ["other"]))
        g.output.append(h.make_tensor_value_info("other", 1, ["fresh", "width"]))
        root = self.build(g)
        args = [np.array(v, np.int64) for v in (1, [0], [1], [0])]
        self.run_model(root, *args, np.ones((2, 3)), reject=True)
        self.run_model(root, *args, np.ones((3, 3)))

    def test_output_dimensions(self):
        for row, shape in [("fresh", [2, "w"]), ("fresh", ["b", 2]), ("fresh", ["rows", "w"]),
                           ("fresh", ["b", "rows"]), ("fresh", ["m", "m"]), ("m", ["m", "w"])]:
            with self.subTest(row=row, shape=shape):
                g = graph()
                g.node[-1].attribute[0].g.output[1].CopyFrom(h.make_tensor_value_info("row_mean", 1, [row]))
                g.output[0].CopyFrom(h.make_tensor_value_info("out", 1, shape))
                root = self.build(g)
                args = [np.array(v, np.int64) for v in (1, [0], [1], [2])]
                err = self.run_model(root, *args, np.ones((2, 3)), reject=True)
                self.assertIn("Loop scan shape mismatch", err)
                args = [np.array(v, np.int64) for v in (2, [0, 0], [1, 1], [0])]
                self.run_model(root, *args, np.ones((2, 2)))

    def test_private_scan(self):
        g = graph()
        g.node.append(h.make_node("Neg", ["out"], ["y"]))
        g.output[0].name = "y"
        root = self.build(g)
        args = [np.array(v, np.int64) for v in (1, [0], [1], [0])]
        y, = self.run_model(root, *args, np.ones((2, 3)))
        np.testing.assert_array_equal(y, -np.ones((1, 3)))

    def test_retry_width(self):
        g = graph()
        g.node[-1].attribute[0].g.output[1].CopyFrom(h.make_tensor_value_info("row_mean", 1, ["rows"]))
        root = self.build(g)
        (root / "retry_test.go").write_text(r'''
package main
import (
    "context"
    "testing"
    "example.org/probe/model"
)
func TestRetry(t *testing.T) {
    p,err:=model.Load("model/weights.bin")
    if err!=nil {t.Fatal(err)}
    vec:=func(n int64) model.IntTensor {return model.IntTensor{Shape:[]int{1},Data:[]int64{n}}}
    x:=model.Input{Trip:model.IntTensor{Data:[]int64{1}},Starts:vec(0),Ends:vec(1),Ids:vec(0),
        Table:model.Tensor{Shape:[]int{1,2},Data:[]float32{2,3}}}
    if y,err:=p.Run(context.Background(),x);err==nil||y.Out.Data!=nil {t.Fatal("width")}
    x.Table=model.Tensor{Shape:[]int{2,2},Data:[]float32{2,3,4,5}}
    if y,err:=p.Run(context.Background(),x);err!=nil||y.Out.Data[1]!=3 {t.Fatal("retry",err)}
}
''')
        subprocess.run(["go", "test", "."], cwd=root, check=True)

    def test_shared_outputs(self):
        for shared in ("batch", "columns", "neither"):
            with self.subTest(shared=shared):
                g = graph()
                g.output[0].CopyFrom(h.make_tensor_value_info("out", 1, ["batch", "columns"]))
                g.input.extend([h.make_tensor_value_info("count", 7, []),
                                h.make_tensor_value_info("other", 1, ["r", "w"])])
                g.node.append(g.node[-1])
                loop = g.node[-1]
                loop.input[0] = "count"
                loop.output[0] = "second"
                body = loop.attribute[0].g
                body.node[7].input[0] = "other"
                body.output[1].CopyFrom(h.make_tensor_value_info("row_mean", 1, ["w"]))
                shape = ["batch" if shared == "batch" else "b", "columns" if shared == "columns" else "c"]
                g.output.append(h.make_tensor_value_info("second", 1, shape))
                root = self.build(g)
                args = [np.array(v, np.int64) for v in (1, [0, 1], [1, 2], [0, 2])]
                args.append(np.ones((1, 2)))
                if shared != "neither":
                    error = self.run_model(root, *args, np.array(2), np.ones((1, 3)), reject=True)
                    self.assertIn("Loop scan shape mismatch", error)
                self.run_model(root, *args, np.array(1), np.ones((1, 2)))
                if shared == "neither":
                    self.run_model(root, *args, np.array(2), np.ones((3, 3)))

    def test_preflight(self):
        root = self.build(graph())
        args = [np.array(v, np.int64) for v in (2, [0, 2], [1, 1], [2, 0])]
        self.assertIn("invalid Loop interval", self.run_model(root, *args, np.ones((2, 1)), reject=True))
        for bad in (-2**63, 2**63-1, -3, 2):
            args = [np.array(v, np.int64) for v in (1, [0, -1], [1, 4], [-2, bad])]
            self.run_model(root, *args, np.ones((2, 1)))
            args[1:3] = [np.array([1]), np.array([2])]
            self.assertIn("Loop index out of range", self.run_model(root, *args, np.ones((2, 1)), reject=True))

    def test_empty_intervals(self):
        root = self.build(graph())
        session = ort.InferenceSession(str(root / "input.onnx"), providers=["CPUExecutionProvider"])
        table = np.arange(12, dtype=np.float32).reshape(4, 3)
        ids = np.array([3, 1, 2], np.int64)
        for starts, ends in [([0, 0], [0, 2]), ([0, 2, 2], [2, 2, 3]), ([1, 3], [3, 3]),
                             ([0, 1, 1, 1], [1, 1, 1, 3]), ([0, 1, 3], [0, 1, 3])]:
            with self.subTest(starts=starts, ends=ends):
                args = [np.array(v, np.int64) for v in (len(starts), starts, ends)] + [ids, table]
                expected = np.zeros((len(starts), 3), np.float32)
                for i, (lo, hi) in enumerate(zip(starts, ends, strict=True)):
                    if lo != hi:
                        expected[i] = table[ids[lo:hi]].mean(axis=0)
                ref, = session.run(None, {v.name: a for v, a in zip(session.get_inputs(), args, strict=True)})
                self.assertTrue(np.isfinite(ref).all())
                np.testing.assert_array_equal(ref, expected)
                actual, = self.run_model(root, *args)
                np.testing.assert_array_equal(actual, expected)


def selection():
    g = graph()
    del g.input[3]
    g.input.extend([h.make_tensor_value_info("tokens", 7, ["batch", "seq"]),
                    h.make_tensor_value_info("valid", 9, ["batch", "seq"])])
    for n in reversed([
        h.make_node("NonZero", ["valid"], ["coords"]),
        h.make_node("Transpose", ["coords"], ["pairs"], perm=[1, 0]),
        h.make_node("GatherND", ["tokens", "pairs"], ["ids"]),
        h.make_node("Shape", ["ids"], ["length"]),
    ]):
        g.node.insert(0, n)
    g.output.append(h.make_tensor_value_info("length", 7, [1]))
    return g


class TestSelectedIDs(unittest.TestCase):
    setUpClass = classmethod(graphs.TestFastGelu.setUpClass.__func__)
    generate = TestLoop.generate
    build = TestLoop.build
    run_model = TestLoop.run_model

    def inputs(self, mask):
        valid = np.array(mask, dtype=bool)
        stops = np.cumsum(valid.sum(axis=1), dtype=np.int64)
        starts = np.concatenate(([0], stops[:-1]))
        tokens = np.arange(valid.size, dtype=np.int64).reshape(valid.shape) % 4
        return [np.array(len(valid)), starts, stops, np.arange(12, dtype=np.float32).reshape(4, 3), tokens, valid]

    def test_selected(self):
        root = self.build(selection())
        session = ort.InferenceSession(str(root / "input.onnx"), providers=["CPUExecutionProvider"])
        for mask in [[[0, 0]], [[0, 0]]*3, [[1, 0, 1], [0, 0, 0], [0, 1, 0]], [[1, 1], [1, 0]]]:
            with self.subTest(mask=mask):
                args = self.inputs(mask)
                expected = np.zeros((len(mask), 3), np.float32)
                for i, row in enumerate(args[4]):
                    selected = row[args[5][i]]
                    if selected.size:
                        expected[i] = args[3][selected].mean(axis=0)
                ref, length = session.run(None, {v.name: a for v, a in zip(session.get_inputs(), args, strict=True)})
                np.testing.assert_array_equal(ref, expected)
                np.testing.assert_array_equal(length, [args[5].sum()])
                y, count = self.run_model(root, *args)
                np.testing.assert_array_equal(y, expected)
                np.testing.assert_array_equal(count, length)

    def test_private(self):
        for name, shape in [("coords", [2, "n"]), ("pairs", ["n", 2]), ("ids", ["n"])]:
            for public in (False, True):
                g = selection()
                if public:
                    g.output.append(h.make_tensor_value_info(name, 7, shape))
                else:
                    g.node.append(h.make_node("Shape", [name], ["extra"]))
                    g.output.append(h.make_tensor_value_info("extra", 7, [len(shape)]))
                self.assertIn("NonZero", self.run_model(self.build(g), *self.inputs([[0]]), reject=True))

    def test_other_uses(self):
        for mode in ("repeat", "no shape", "default", "identity", "other loop"):
            g = selection()
            if mode == "repeat":
                g.node[-1].attribute[0].g.node[0].input[0] = "ids"
            elif mode == "no shape":
                del g.node[3]
                del g.output[1]
            elif mode == "other loop":
                g.node.append(g.node[-1])
                g.node[-1].output[0] = "second"
                g.output.append(h.make_tensor_value_info("second", 1, ["batch", "width"]))
            elif mode == "default":
                del g.node[1].attribute[:]
            else:
                g.node[1].attribute[0].ints[:] = [0, 1]
            self.assertIn("NonZero", self.run_model(self.build(g), *self.inputs([[0]]), reject=True))

    def test_malformed(self):
        for i in range(4):
            for mutate in ("arity", "attr", "output"):
                g = selection()
                n = g.node[i]
                if mutate == "arity":
                    n.input.pop()
                elif mutate == "attr":
                    n.attribute.append(h.make_attribute("unexpected", 0))
                else:
                    n.output.pop()
                self.generate(g, (("", 14),), True)

    def test_dynamic_rank(self):
        for i, name, kind in [(0, "valid", 9), (2, "tokens", 7)]:
            g = selection()
            v = next(v for v in g.input if v.name == name)
            v.CopyFrom(h.make_tensor_value_info(name, kind, [1]))
            g.node[i].input[0] = "dynamic"
            g.node.insert(0, h.make_node("Cast", [name], ["dynamic"], to=kind))
            args = self.inputs([[0]])
            j = -1 if kind == 9 else -2
            args[j] = args[j].flatten()
            self.assertIn("matrix", self.run_model(self.build(g), *args, reject=True))

    def test_bounds(self):
        root = self.build(selection())
        for mask in [[[]], [[0]]]:
            args = self.inputs(mask)
            args[0] = np.array(0 if mask[0] else 1)
            self.run_model(root, *args, reject=True)
        for lo, hi in ((0, 1), (1, 1), (-1, -1)):
            args = self.inputs([[0]])
            args[1][0], args[2][0] = lo, hi
            self.assertIn("interval", self.run_model(root, *args, reject=True))

    def test_fused_selection(self):
        g = selection()
        norm = graphs.fused_graph()
        g.initializer.extend(norm.initializer)
        for n in reversed(norm.node[1:]):
            if n.input[0] == "a":
                n.input[0] = "table"
            g.node.insert(0, n)
        g.node[-1].attribute[0].g.node[7].input[0] = "y"
        root = self.build(g)
        self.assertTrue((root / "model/fusedLayerNorm.go").exists())
        y, length = self.run_model(root, *self.inputs([[0]]))
        np.testing.assert_array_equal(y, np.zeros((1, 3)))
        np.testing.assert_array_equal(length, [0])

    def test_retention(self):
        g = selection()
        g.node[2].attribute.append(h.make_attribute("batch_dims", 0))
        root = self.build(g)
        (root / "model/retain_test.go").write_text(r'''package model
import ("context"; "testing"; "slices")
type cancel struct { context.Context; left int }
func (c *cancel) Err() error {
    c.left--
    if c.left<=0 {return context.Canceled}
    return nil
}
func TestRetain(t *testing.T) {
    p,err:=Load("weights.bin")
    if err!=nil {t.Fatal(err)}
    z:=IntTensor{[]int{3},[]int64{0,0,0}}
    x:=Input{Trip:IntTensor{Data:[]int64{3}},Starts:z,Ends:z,
        Table:Tensor{[]int{1,1},[]float32{3}},Tokens:IntTensor{[]int{3,1},[]int64{0,0,0}},
        Valid:BoolTensor{[]int{3,1},[]bool{false,false,false}}}
    a,err:=p.Run(t.Context(),x)
    if err!=nil {t.Fatal(err)}
    if y,err:=p.Run(&cancel{t.Context(),15},x);err!=context.Canceled||y.Out.Data!=nil {t.Fatal(err)}
    x.Valid.Data[2]=true
    x.Ends=IntTensor{[]int{3},[]int64{0,0,1}}
    b,err:=p.Run(t.Context(),x)
    if err!=nil||!slices.Equal(b.Out.Data,[]float32{0,0,3})||b.Length.Data[0]!=1{t.Fatal(err)}
    b.Out.Data[0]=4
    if !slices.Equal(a.Out.Data,[]float32{0,0,0})||a.Length.Data[0]!=0||x.Table.Data[0]!=3 {t.Fatal("alias")}
}
''')
        subprocess.run(["go", "test", "./model"], cwd=root, check=True)
