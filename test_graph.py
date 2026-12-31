import os
import unittest

import onnx

from graph import analyze


class GraphTest(unittest.TestCase):
    def test_models(self):
        for key, width, heads, count in [("MODEL", 256, 4, 10), ("E5_MODEL", 384, 12, 12)]:
            with self.subTest(key):
                model = onnx.load(os.environ[key], load_external_data=False)
                ir = analyze(model)
                self.assertEqual((ir.width, ir.heads, len(ir.layers)), (width, heads, count))
                self.assertEqual(ir.layers[0].qkv.shape, (width, width*3))
                self.assertEqual(ir.layers[-1].wo.shape, (width*4, width))
                self.assertEqual(len(ir.layers[0].qkv.weights), 3 if width == 384 else 1)
                if width == 256:
                    self.assertEqual([i for i, l in enumerate(ir.layers) if not l.local], [0, 3, 6, 9])
                else:
                    self.assertEqual(ir.layers[0].wi.shape, (384, 1536))
                    self.assertEqual(ir.layers[1].input, ir.layers[0].output)
                model.graph.node[4].op_type = "Unsupported"
                with self.assertRaisesRegex(ValueError, "node 4.*Unsupported"):
                    analyze(model)

    def test_edges(self):
        g = onnx.load(os.environ["E5_MODEL"], load_external_data=False)
        nodes = g.graph.node
        nodes[80].attribute[0].i = 1
        with self.assertRaisesRegex(ValueError, "node 80.*axis"):
            analyze(g)
        nodes[80].attribute[0].i = 3
        nodes[96].input[1] = nodes[32].output[0]
        with self.assertRaisesRegex(ValueError, "node 96.*residual"):
            analyze(g)
        nodes[96].input[1] = nodes[30].output[0]
        nodes[31].input[1] = nodes[108].input[1]
        with self.assertRaisesRegex(ValueError, "node 31.*shape"):
            analyze(g)

    def test_external_data(self):
        from unittest.mock import patch
        from generate import generate
        import tempfile
        from pathlib import Path

        for placement in ("initializer", "Constant"):
            with self.subTest(placement), tempfile.TemporaryDirectory() as d:
                model = onnx.ModelProto()
                graph = model.graph
                if placement == "initializer":
                    tensor = graph.initializer.add()
                else:
                    node = graph.node.add(op_type="Constant")
                    tensor = node.attribute.add(name="value", type=onnx.AttributeProto.TENSOR).t
                tensor.name = "external"
                tensor.data_location = onnx.TensorProto.EXTERNAL
                tensor.external_data.add(key="location", value="never-open")
                path = Path(d)/"synthetic.onnx"
                path.write_bytes(model.SerializeToString())
                with patch("onnx.numpy_helper.to_array", side_effect=AssertionError), \
                     patch("onnx.external_data_helper.load_external_data_for_tensor", side_effect=AssertionError):
                    with self.assertRaisesRegex(ValueError, "external data.*external"):
                        generate(path)

    def test_attention_roles_follow_edges(self):
        model = onnx.load(os.environ["E5_MODEL"], load_external_data=False)
        nodes = model.graph.node
        expected = analyze(model).layers[0].qkv
        for i in (31, 32):
            saved = onnx.NodeProto()
            saved.CopyFrom(nodes[i])
            nodes[i].CopyFrom(nodes[i+2])
            nodes[i+2].CopyFrom(saved)
        self.assertEqual(analyze(model).layers[0].qkv, expected)
        nodes[76].input[0] = nodes[76].input[1]
        with self.assertRaisesRegex(ValueError, "QKV"):
            analyze(model)

    def test_embedding_roles_follow_indices(self):
        model = onnx.load(os.environ["E5_MODEL"], load_external_data=False)
        nodes = model.graph.node
        expected = analyze(model)
        self.assertEqual(expected.embedding, tuple(
            nodes[i].input[0] for i in (15, 16, 18)))
        original = [n.SerializeToString() for n in nodes[15:19]]
        for order in ((16, 15, 17, 18), (18, 16, 15, 17)):
            with self.subTest(order):
                for slot, index in enumerate(order, 15):
                    nodes[slot].ParseFromString(original[index-15])
                self.assertEqual(analyze(model), expected)

    def test_invalid_embedding_roles(self):
        model = onnx.load(os.environ["E5_MODEL"], load_external_data=False)
        nodes = model.graph.node
        for i, arg, replacement, diagnostic in (
            (16, 1, "input_ids", "duplicate embedding role"),
            (16, 0, nodes[15].input[0], "duplicate embedding table"),
            (18, 1, "attention_mask", "embedding indices"),
            (18, 1, nodes[11].output[0], "embedding indices"),
            (14, 0, nodes[16].input[0], "position"),
            (14, 2, nodes[12].output[0], "position"),
            (7, 0, "attention_mask", "position"),
        ):
            with self.subTest(i=i, arg=arg, replacement=replacement):
                old = nodes[i].input[arg]
                nodes[i].input[arg] = replacement
                try:
                    with self.assertRaisesRegex(ValueError, diagnostic):
                        analyze(model)
                finally:
                    nodes[i].input[arg] = old

    def test_swapped_embedding_indices(self):
        model = onnx.load(os.environ["E5_MODEL"], load_external_data=False)
        nodes = model.graph.node
        nodes[15].input[1], nodes[16].input[1] = "token_type_ids", "input_ids"
        with self.assertRaisesRegex(ValueError, "type embedding shape"):
            analyze(model)
