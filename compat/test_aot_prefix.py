import subprocess
import unittest

from onnx import helper as h

from compat import test_aot_fast_gelu as graphs
from compat import test_aot_reduce_sum as reductions

value = reductions.value
node = h.make_node


def graph():
    params = [h.make_tensor(k, 7, [1], [v]) for k, v in
              [("zero", 0), ("end", -1), ("axis", 0), ("step", 1)]]
    params.append(h.make_tensor("dim", 7, [], [0]))
    nodes = [node("Slice", ["x", "zero", "end", "axis", "step"], ["part"]),
             node("CumSum", ["part", "dim"], ["sums"]),
             node("Concat", ["zero", "sums"], ["y"], axis=0)]
    return h.make_graph(nodes, "prefix", [value("x", ["b"])], [value("y", ["b"])], params)


class TestPrefix(unittest.TestCase):
    setUpClass = classmethod(graphs.TestFastGelu.setUpClass.__func__)
    compare = reductions.TestReduceSum.compare

    def build(self, g, reject=False):
        root = graphs.TestFastGelu.generate(self, g, (("", 14),), reject)
        if not reject:
            (root / "main.go").write_bytes((graphs.ROOT / "compat/main.go.txt").read_bytes())
            return root

    def test_sizes(self):
        root = self.build(graph())
        for x in [[2], [0], [2, 0, 1], [2, 3, 1], [-1, 4, 0]]:
            self.compare(root, x)
        self.compare(root, [2**63-1, 1, 0], reject="CumSum overflow")
        for name in ["slice", "cumSum", "concat"]:
            self.assertTrue((root / "model" / (name + ".go")).exists())
        (root / "model" / "prefix_test.go").write_text('''package model
import ("context"; "slices"; "testing")
func TestHold(t *testing.T) {
 p,err:=Load("weights.bin");if err!=nil{t.Fatal(err)}
 x:=IntTensor{[]int{1},[]int64{3}}
 ctx,cancel:=context.WithCancel(t.Context());cancel()
 if _,err:=p.Run(ctx,Input{X:x});err==nil{t.Fatal("expected cancellation")}
 y,err:=p.Run(t.Context(),Input{X:x});if err!=nil{t.Fatal(err)}
 y.Y.Data[0]=7
 z,err:=p.Run(t.Context(),Input{X:x});if err!=nil{t.Fatal(err)}
 if x.Data[0]!=3 || z.Y.Data[0]!=0 || y.Y.Data[0]!=7 {t.Fatal("output alias")}
 zero:=IntTensor{[]int{1},[]int64{0}}
 v:=prefixConcat(nil,0,zero,IntTensor{Shape:[]int{0}})
 v.Data[0]=9
 if !slices.Equal(zero.Data,[]int64{0}) {t.Fatal("constant changed")}
}
''')
        subprocess.run(["go", "test", "./model"], cwd=root, check=True)

    def test_constants(self):
        g = graph()
        del g.initializer[:]
        for t in graph().initializer:
            if t.name == "dim":
                t = h.make_tensor("dim", 6, [], [0])
            g.node.insert(0, node("Constant", [], [t.name], value=t))
        g.node.append(node("Shape", ["y"], ["size"]))
        g.output[0].CopyFrom(value("size", [1]))
        self.compare(self.build(g), [1])

    def test_fusion(self):
        g = graph()
        other = graphs.fused_graph()
        other.node[0].CopyFrom(node("Cast", ["data"], ["a"], to=1))
        other.node[-1].output[0] = "norm"
        g.node.extend(other.node)
        g.input.append(value("data", [1, 3], 1))
        g.output.append(value("norm", [1, 3], 1))
        g.initializer.extend(other.initializer)
        root = self.build(g)
        code = (root / "model/model.go").read_text()
        for name in ["prefixSlice", "prefixCumSum", "prefixConcat", "fusedLayerNorm"]:
            self.assertEqual(code.count(":= " + name + "("), 1)

    def normal(self, g):
        root = self.build(g)
        self.assertFalse((root / "model/prefix.go").exists())
        return root

    def test_uses(self):
        for name in ["part", "sums"]:
            g = graph()
            g.output.append(value(name, ["n"]))
            self.compare(self.normal(g), [1], reject="invalid or oversized shape")
            g = graph()
            g.node.append(node("Add", [name, name], ["z"]))
            g.output.append(value("z", ["n"]))
            self.normal(g)
        g = graph()
        g.node[-1].input.extend(["sums"])
        self.normal(g)

    def test_bounds(self):
        for i in range(5):
            g = graph()
            g.initializer[i].int64_data[0] += 1 if i != 4 else -1
            self.normal(g)
            g = graph()
            t = g.initializer.pop(i)
            g.input.append(value(t.name, list(t.dims)))
            root = self.normal(g)
            if i == 1:
                self.compare(root, [1], [-1], reject="invalid or oversized shape")
        g = graph()
        g.node[0].input.pop()
        self.normal(g)
        g = graph()
        g.node[-1].input.reverse()
        self.normal(g)
        g = graph()
        g.node[-1].attribute[0].i = -1
        self.normal(g)
        for dims in [[], [2], [1, 1]]:
            g = graph()
            g.initializer[1].CopyFrom(h.make_tensor("end", 7, dims, [-1] * (2 if dims == [2] else 1)))
            self.normal(g)
        g = graph()
        g.input[0].CopyFrom(value("x", [1, 2]))
        self.compare(self.build(g), [[2, 3]], reject="invalid or oversized shape")

    def test_parameters(self):
        g = graph()
        g.node[1].attribute.extend([h.make_attribute("exclusive", 0), h.make_attribute("reverse", 0)])
        self.compare(self.build(g), [1])
        for attr in ("exclusive", "reverse"):
            g = graph()
            g.node[1].attribute.append(h.make_attribute(attr, 1))
            self.build(g, reject=True)
        g = graph()
        g.node[0].input[3] = ""
        self.normal(g)
        g = graph()
        g.input[0].CopyFrom(value("x", [1], 1))
        self.build(g, reject=True)
        g = graph()
        g.initializer[-1].CopyFrom(h.make_tensor("dim", 7, [1], [0]))
        self.build(g, reject=True)

    def test_invalid(self):
        for i in range(3):
            g = graph()
            del g.node[i].input[:]
            self.build(g, reject=True)
            g = graph()
            g.node[i].attribute.append(h.make_attribute("other", 0))
            self.build(g, reject=True)
        for i in range(5):
            g = graph()
            t = g.initializer[i]
            t.CopyFrom(h.make_tensor(t.name, 1, t.dims, [0.0]))
            self.build(g, reject=True)
