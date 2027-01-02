import subprocess
import unittest

import numpy as np
from onnx import helper as h

from compat import test_aot_reduce_sum as reductions

value = reductions.value


def cumulative(**attrs):
    return h.make_node("CumSum", ["x", "a"], ["y"], **attrs)


class TestCumSum(unittest.TestCase):
    setUpClass = classmethod(reductions.TestReduceSum.setUpClass.__func__)
    generate = reductions.TestReduceSum.generate
    compare = reductions.TestReduceSum.compare

    def test_vector(self):
        for axis, attrs in [(0, {}), (-1, {"exclusive": 0, "reverse": 0})]:
            a = h.make_tensor("a", 7, [], [axis])
            root = self.generate([value("x", ["n"])], [cumulative(**attrs)], ["n"], weights=[a])
            self.compare(root, [0])
            self.compare(root, [3, -1, 4, 0])

    def test_dynamic(self):
        inputs = [value("x", ["n"]), value("a", [])]
        root = self.generate(inputs, [cumulative()], ["n"])
        for axis in [1, -2]:
            self.compare(root, [1, 2], axis, reject="CumSum")
        top = 2**63 - 1
        low = -top - 1
        for data in [[top, 1, -1], [low, -1, 1]]:
            self.compare(root, data, 0, reject="CumSum overflow")
        self.compare(root, [top, -1, 1], -1)
        self.compare(root, [low, 1, -1], 0)
        for x, a in [(1, 0), ([[1]], 0), ([1], [0])]:
            nodes = [h.make_node("Cast", ["u"], ["x"], to=7), h.make_node("Cast", ["v"], ["a"], to=7),
                     cumulative()]
            root = self.generate([value("u", np.shape(x)), value("v", np.shape(a))], nodes, [1])
            self.compare(root, x, a, reject="CumSum")

    def test_reject(self):
        x, a = value("x", [2]), value("a", [])
        for inputs in [[], [x], [x, a, value("z", [])], [value("x", []), a], [value("x", [1, 2]), a],
                       [value("x", [2], 1), a], [x, value("a", [], 1)], [x, value("a", [1])]]:
            node = h.make_node("CumSum", [v.name for v in inputs], ["y"])
            self.generate(inputs, [node], [2], reject="CumSum")
        for version in [11, 17, 18]:
            self.generate([x, a], [cumulative()], [2], version, reject="CumSum")
        for key in ["exclusive", "reverse"]:
            for bad in [1, -1, 0.0]:
                self.generate([x, a], [cumulative(**{key: bad})], [2], reject="CumSum")
        for axis in [1, -2]:
            t = h.make_tensor("a", 7, [], [axis])
            self.generate([x], [cumulative()], [2], weights=[t], reject="CumSum")

    def test_after_failure(self):
        root = self.generate([value("x", [2]), value("a", [])], [cumulative()], [2])
        (root / "model" / "cum_test.go").write_text('''package model
import ("slices"; "testing")
func TestAfterFailure(t *testing.T) {
 p,err:=Load("weights.bin"); if err!=nil{t.Fatal(err)}
 x:=IntTensor{[]int{2},[]int64{1<<63-1,1}}
 a:=IntTensor{[]int{},[]int64{0}}
 if _,err:=p.Run(t.Context(),Input{X:x,A:a});err==nil{t.Fatal("expected overflow")}
 x.Data[0]=4
 y,err:=p.Run(t.Context(),Input{X:x,A:a});if err!=nil{t.Fatal(err)}
 if !slices.Equal(x.Data,[]int64{4,1}) || !slices.Equal(y.Y.Data,[]int64{4,5}) {t.Fatal("invalid result")}
}
''')
        subprocess.run(["go", "test", "./model"], cwd=root, check=True)

    def test_prefix(self):
        for raw in [False, True]:
            for axis in [0, -1]:
                data = np.array(axis, dtype="<i4").tobytes() if raw else [axis]
                a = h.make_tensor("axis", 6, [], data, raw=raw)
                weights = [h.make_tensor(name, 7, [1], [v])
                           for name, v in [("last", 1), ("start", 0), ("end", -1)]]
                nodes = [h.make_node("ReduceSum", ["mask", "last"], ["sums"], keepdims=0),
                         h.make_node("Slice", ["sums", "start", "end"], ["x"]),
                         h.make_node("Constant", [], ["a"], value=a), cumulative()]
                root = self.generate([value("mask", ["b", "s"])], nodes, ["n"], weights=weights)
                self.compare(root, [[1, 1], [1, 0], [0, 0], [1, 1]])

    def test_shared_axis(self):
        axis = h.make_tensor("axis", 6, [], [0])
        nodes = [h.make_node("Constant", [], ["a"], value=axis),
                 h.make_node("CumSum", ["x", "a"], ["z"]),
                 h.make_node("CumSum", ["z", "a"], ["y"])]
        root = self.generate([value("x", [3])], nodes, [3])
        self.compare(root, [1, 2, 3])

    def test_int32_reject(self):
        x = value("x", [2])
        a = h.make_tensor("a", 6, [], [0])
        self.generate([x], [cumulative()], [2], weights=[a], reject="unsupported tensor type")
        for dims, data in [([1], [0]), ([], [1]), ([], [-2])]:
            axis = h.make_node("Constant", [], ["a"], value=h.make_tensor("a", 6, dims, data))
            self.generate([x], [axis, cumulative()], [2], reject="CumSum")
        for change in ["raw", "both", "empty", "extra", "ints", "floats", "location", "external"]:
            axis = h.make_node("Constant", [], ["a"], value=a)
            t = axis.attribute[0].t
            if change == "raw":
                t.ClearField("int32_data")
                t.raw_data = b"x"
            elif change == "both":
                t.raw_data = bytes(4)
            elif change == "empty":
                t.ClearField("int32_data")
            elif change == "extra":
                t.int32_data.append(0)
            elif change == "ints":
                t.int64_data.append(1)
            elif change == "floats":
                t.float_data.append(0)
            elif change == "location":
                t.data_location = 1
            else:
                t.external_data.add(key="location", value="other")
            self.generate([x], [axis, cumulative()], [2], reject="CumSum")
        axis = h.make_node("Constant", [], ["a"], value=a)
        other = h.make_node("Cast", ["a"], ["z"], to=7)
        for nodes in [[axis, other, cumulative()], [axis, h.make_node("Cast", ["x"], ["y"], to=7)],
                      [axis, h.make_node("CumSum", ["a", "x"], ["y"])]]:
            self.generate([x], nodes, [2], reject="unsupported tensor type")
        axis.output[0] = "y"
        self.generate([x], [axis, h.make_node("CumSum", ["x", "y"], ["z"])], [], reject="unsupported tensor type")

    def test_mixed_data(self):
        for data in ([0], bytes(4)):
            for field, item in (("string_data", b""), ("double_data", 0.0), ("uint64_data", 0)):
                with self.subTest(data=data, field=field):
                    t = h.make_tensor("a", 6, [], data, raw=isinstance(data, bytes))
                    getattr(t, field).append(item)
                    axis = h.make_node("Constant", [], ["a"], value=t)
                    self.generate([value("x", [2])], [axis, cumulative()], [2], reject="CumSum")
