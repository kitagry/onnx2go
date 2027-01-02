import hashlib
import json
import struct
import subprocess
import unittest

from onnx import helper as h
import onnxruntime as ort

from compat import test_aot_fast_gelu as graphs

node = h.make_node
value = h.make_tensor_value_info


def constant(bit, raw=False):
    data = bytes([bit]) if raw else [bit]
    return node("Constant", [], ["flag"], value=h.make_tensor("flag", 9, [], data, raw=raw))


class TestBoolConstant(unittest.TestCase):
    setUpClass = classmethod(graphs.TestFastGelu.setUpClass.__func__)

    def build(self, nodes, outputs, weights=(), version=14, reject=False):
        graph = h.make_graph(nodes, "constants", [], outputs, list(weights))
        return graphs.TestFastGelu.generate(self, graph, (("", version),), reject)

    def compare(self, root):
        (root / "main.go").write_bytes((graphs.ROOT / "compat/main.go.txt").read_bytes())
        result = subprocess.run(["go", "run", ".", "model/weights.bin"], cwd=root, input="[]",
                                text=True, capture_output=True, check=True)
        session = ort.InferenceSession(str(root / "input.onnx"), providers=["CPUExecutionProvider"])
        for actual, expected in zip(json.loads(result.stdout), session.run(None, {}), strict=True):
            self.assertEqual(actual["Shape"], list(expected.shape))
            self.assertEqual(actual["Data"], expected.flatten().tolist())

    def test_scalar(self):
        for raw in [True, False]:
            for bit in [0, 1]:
                root = self.build([constant(bit, raw)], [value("flag", 9, [])])
                self.assertEqual((root / "model/weights.bin").read_bytes(), b"")
                self.assertIn(hashlib.sha256(b"").hexdigest(), (root / "model/model.go").read_text())
                self.compare(root)
        (root / "model" / "flag_test.go").write_text('''package model
import ("os"; "testing")
func TestFlag(t *testing.T) {
 path:=t.TempDir()+"/other"
 if err:=os.WriteFile(path,[]byte{0},0600);err!=nil{t.Fatal(err)}
 if _,err:=Load(path);err==nil{t.Fatal("invalid checksum accepted")}
 p,err:=Load("weights.bin");if err!=nil{t.Fatal(err)}
 x,err:=p.Run(t.Context(),Input{});if err!=nil{t.Fatal(err)}
 if x.Flag.Shape==nil || len(x.Flag.Shape)!=0 || !x.Flag.Data[0]{t.Fatal("invalid scalar")}
 x.Flag.Data[0]=false
 y,err:=p.Run(t.Context(),Input{});if err!=nil{t.Fatal(err)}
 if !y.Flag.Data[0] || x.Flag.Data[0]{t.Fatal("output changed")}
}
''')
        subprocess.run(["go", "test", "./model"], cwd=root, check=True)

    def test_casts(self):
        for bit in [0, 1]:
            nodes = [constant(bit)]
            outputs = [value("flag", 9, [])]
            for name, kind in [("b", 9), ("i", 7), ("f", 1)]:
                nodes.append(node("Cast", ["flag"], [name], to=kind))
                outputs.append(value(name, kind, []))
            self.compare(self.build(nodes, outputs))

    def test_weights(self):
        weights = [h.make_tensor("i", 7, [2], [-5, 2]), h.make_tensor("f", 1, [2], [3.5, -1.25])]
        nodes = [node("Constant", [], ["n"], value=h.make_tensor("n", 7, [], [6])),
                 node("Constant", [], ["v"], value=h.make_tensor("v", 1, [], [2.5]))]
        outputs = [value("i", 7, [2]), value("f", 1, [2]), value("n", 7, []), value("v", 1, [])]
        for with_flag in [False, True]:
            if with_flag:
                nodes.insert(1, constant(1))
                outputs.append(value("flag", 9, []))
            root = self.build(nodes, outputs, weights)
            self.assertEqual((root / "model/weights.bin").read_bytes(), struct.pack("<fffqqq", 3.5, -1.25, 2.5, -5, 2, 6))
            self.compare(root)

    def test_reject(self):
        outputs = [value("flag", 9, [])]
        for version in [11, 17, 18]:
            self.build([constant(1)], outputs, version=version, reject=True)
        self.build([], outputs, [h.make_tensor("flag", 9, [], [1])], reject=True)
        self.build([constant(0)], [value("flag", 9, [1])], reject=True)
        bad = node("Cast", ["flag"], ["y"], to=9)
        bad.attribute[0].t.CopyFrom(h.make_tensor("extra", 9, [], [0]))
        self.build([constant(1), bad], [value("y", 9, [])], reject=True)
        for change in ["raw_length", "domain", "name", "type", "extra", "rank", "raw", "value", "mixed", "none",
                       "long", "ints", "floats", "location", "external", "negative"]:
            with self.subTest(change=change):
                n = constant(1)
                a = n.attribute[0]
                t = a.t
                if change == "domain":
                    n.domain = "custom"
                elif change == "name":
                    a.name = "other"
                elif change == "type":
                    a.type = 2
                elif change == "extra":
                    n.attribute.append(h.make_attribute("other", 1))
                elif change == "rank":
                    t.dims.append(1)
                elif change == "raw_length":
                    t.ClearField("int32_data")
                    t.raw_data = bytes([0, 1])
                elif change == "raw":
                    t.ClearField("int32_data")
                    t.raw_data = bytes([2])
                elif change == "value":
                    t.int32_data[0] = 2
                elif change == "negative":
                    t.int32_data[0] = -1
                elif change == "mixed":
                    t.raw_data = bytes([1])
                elif change == "none":
                    t.ClearField("int32_data")
                elif change == "long":
                    t.int32_data.append(0)
                elif change == "ints":
                    t.int64_data.append(0)
                elif change == "floats":
                    t.float_data.append(0)
                elif change == "location":
                    t.data_location = 1
                else:
                    t.external_data.add(key="location", value="other")
                self.build([n], outputs, reject=True)

    def test_mixed_data(self):
        for raw in (False, True):
            for field, item in (("string_data", b""), ("double_data", 0.0), ("uint64_data", 0)):
                with self.subTest(raw=raw, field=field):
                    n = constant(1, raw)
                    getattr(n.attribute[0].t, field).append(item)
                    self.build([n], [value("flag", 9, [])], reject=True)
