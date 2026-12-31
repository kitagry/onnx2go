from collections import defaultdict
from dataclasses import dataclass

import onnx
from onnx import numpy_helper

OPS = set("""
Abs Add Cast Concat Constant Cos Div Equal Erf Expand Gather Gemm LessOrEqual
MatMul Mul Neg Pow Range ReduceMean Reshape Shape SimplifiedLayerNormalization
Sin Slice Softmax Split Sqrt Squeeze Sub Transpose Unsqueeze Where
""".split())


@dataclass(frozen=True)
class Linear:
    weights: tuple
    biases: tuple
    shape: tuple


@dataclass(frozen=True)
class Layer:
    input: str
    output: str
    qkv: Linear
    proj: Linear
    wi: Linear
    wo: Linear
    attention_norm: tuple
    ffn_norm: tuple
    rotary: str | None
    local: bool


@dataclass
class Encoder:
    embedding: tuple
    initial_norm: tuple
    width: int
    heads: int
    epsilon: float
    layers: list
    classifier: tuple

    @property
    def embedding_only(self):
        return not self.classifier


class Graph:
    def __init__(self, graph):
        self.nodes = graph.node
        self.weights = {t.name: t for t in graph.initializer}
        self.source = {}
        self.users = defaultdict(list)
        for i, n in enumerate(self.nodes):
            if not ((not n.domain and n.op_type in OPS) or
                    (n.domain, n.op_type) == ("com.microsoft", "FastGelu")):
                self.fail(i, "unsupported operator")
            for key in n.input:
                self.users[key].append(i)
            for key in n.output:
                self.source[key] = i

    def fail(self, i, why):
        n = self.nodes[i]
        raise ValueError(f"node {i} {n.domain}::{n.op_type} {n.name}: {why}")

    def attr(self, i, name):
        for a in self.nodes[i].attribute:
            if a.name == name:
                return onnx.helper.get_attribute_value(a)
        self.fail(i, f"missing {name}")

    def value(self, key):
        t = self.weights.get(key)
        if t is None:
            t = self.attr(self.source[key], "value")
        return numpy_helper.to_array(t)

    def next(self, i, op):
        users = [j for j in self.users[self.nodes[i].output[0]] if self.nodes[j].op_type == op]
        if len(users) != 1:
            self.fail(i, f"expected one {op} consumer")
        return users[0]

    def ancestors(self, i, stop):
        seen, todo = set(), [i]
        while todo:
            j = todo.pop()
            if j not in seen and j not in stop:
                seen.add(j)
                todo.extend(self.source[x] for x in self.nodes[j].input if x in self.source)
        return seen

    def affine(self, i, op):
        j = self.next(i, op)
        keys = [v for v in self.nodes[j].input if v in self.weights]
        if len(keys) != 1 or tuple(self.weights[keys[0]].dims) != (self.width,):
            self.fail(j, "invalid normalization parameter")
        return j, keys[0]

    def norm(self, i):
        mean = self.next(i, "ReduceMean")
        if self.attr(mean, "axes") != [-1]:
            self.fail(mean, "normalization axes")
        sub = self.next(mean, "Sub")
        if self.nodes[sub].input[0] != self.nodes[i].output[0]:
            self.fail(sub, "centering input")
        if not self.bert:
            end, scale = self.affine(sub, "SimplifiedLayerNormalization")
            eps = self.attr(end, "epsilon")
            params = (scale,)
        else:
            power = self.next(sub, "Pow")
            var = self.next(power, "ReduceMean")
            add = self.next(var, "Add")
            eps = float(self.value(self.nodes[add].input[1]))
            div = self.next(self.next(add, "Sqrt"), "Div")
            if self.nodes[div].input[0] != self.nodes[sub].output[0]:
                self.fail(div, "normalization input")
            mul, scale = self.affine(div, "Mul")
            end, bias = self.affine(mul, "Add")
            params = (scale, bias)
        if getattr(self, "epsilon", eps) != eps:
            self.fail(end, "inconsistent epsilon")
        self.epsilon = eps
        return end, params

    def linear(self, indices, k, n):
        weights, biases = [], []
        for i in indices:
            key = self.nodes[i].input[1]
            if tuple(self.weights[key].dims) != (k, n):
                self.fail(i, f"expected weight shape {(k, n)}")
            weights.append(key)
            end = i
            if self.bert:
                end = self.next(i, "Add")
                bias = self.nodes[end].input[0]
                if bias not in self.weights or tuple(self.weights[bias].dims) != (n,):
                    self.fail(end, "bias shape")
                biases.append(bias)
        return end, Linear(tuple(weights), tuple(biases), (k, n*len(weights)))

    def residual(self, i, skip):
        add = self.next(i, "Add")
        if self.nodes[skip].output[0] not in self.nodes[add].input:
            self.fail(add, "residual input")
        return add

    def attention(self, soft, queries, start, projection):
        nodes = self.nodes
        if self.attr(soft, "axis") not in (-1, 3):
            self.fail(soft, "softmax axis")
        add = self.source[nodes[soft].input[0]]
        if nodes[add].op_type != "Add":
            self.fail(add, "missing mask")
        mask = self.source[nodes[add].input[1]]
        av = self.next(soft, "MatMul")
        if av not in self.ancestors(projection, {soft}):
            self.fail(projection, "missing attention values")
        path = self.ancestors(av, {start, mask})
        if not set(queries).issubset(path):
            self.fail(soft, "disconnected QKV")
        reshape = self.next(self.next(queries[0], "Add") if self.bert else queries[0], "Reshape")
        shape = self.source[nodes[reshape].input[1]]
        heads, dim = [int(self.value(x).item()) for x in nodes[shape].input[-2:]]
        if heads*dim != self.width or getattr(self, "heads", heads) != heads:
            self.fail(shape, "head shape")
        self.heads = heads
        if self.bert:
            div = self.source[nodes[add].input[0]]
            if nodes[div].op_type != "Div" or abs(self.value(nodes[div].input[1]).item()-dim**.5) > 1e-6:
                self.fail(div, "attention scale")
            if nodes[mask].op_type != "Mul":
                self.fail(mask, "padding mask")
            qk = self.source[nodes[div].input[0]]
            if nodes[qk].op_type != "MatMul":
                self.fail(qk, "expected attention dot product")
            roles = []
            for edge in (*nodes[qk].input, nodes[av].input[1]):
                sources = self.ancestors(self.source[edge], {start}).intersection(queries)
                if len(sources) != 1:
                    self.fail(qk, "ambiguous QKV projections")
                roles.append(sources.pop())
            if set(roles) != set(queries):
                self.fail(qk, "invalid QKV projections")
            return roles, None, False
        freqs = [nodes[j].input[0] for j in path if nodes[j].op_type == "Expand"
                 and nodes[j].input[0] in self.weights]
        if len(freqs) != 1 or nodes[mask].op_type != "Where":
            self.fail(soft, "rotary frequencies or mask")
        local = any(nodes[j].op_type == "LessOrEqual" for j in self.ancestors(mask, {start}))
        return queries, freqs[0], local


def reject_external(message):
    if isinstance(message, onnx.TensorProto):
        if message.data_location == onnx.TensorProto.EXTERNAL or message.external_data:
            raise ValueError(f"unsupported external data in tensor {message.name!r}")
        return
    for field, value in message.ListFields():
        if field.message_type is not None:
            for child in value if field.is_repeated else (value,):
                reject_external(child)


def analyze(model):
    reject_external(model)
    graph = model.graph
    g = Graph(graph)
    nodes = g.nodes
    inputs = [x.name for x in graph.input]
    g.bert = "token_type_ids" in inputs
    if inputs != ["input_ids", "attention_mask"] + (["token_type_ids"] if g.bert else []):
        raise ValueError(f"unsupported inputs {inputs}")
    gathers = [i for i, n in enumerate(nodes) if n.op_type == "Gather" and n.input[0] in g.weights]
    emb = tuple(nodes[i].input[0] for i in gathers)
    if len(emb) != (3 if g.bert else 1):
        raise ValueError("unexpected embedding tables")
    width = g.width = g.weights[emb[0]].dims[1]
    start = gathers[0]
    for gather in gathers[1:]:
        start = g.residual(gather, start)
    start, initial = g.norm(start)
    matrices = [i for i, n in enumerate(nodes) if n.op_type == "MatMul" and n.input[1] in g.weights]
    softmax = [i for i, n in enumerate(nodes) if n.op_type == "Softmax"]
    step = 6 if g.bert else 4
    if not softmax or len(matrices) != len(softmax)*step + int(not g.bert):
        raise ValueError("incomplete encoder projections")
    layers = []
    for index, soft in enumerate(softmax):
        qs = matrices[index*step:(index+1)*step]
        *queries, p, a, b = qs
        pre, an = (start, ()) if g.bert or not index else g.norm(start)
        for q in queries:
            if nodes[q].input[0] != nodes[pre].output[0]:
                g.fail(q, "layer input")
        queries, freq, local = g.attention(soft, queries, pre, p)
        _, qkv = g.linear(queries, width, width if g.bert else 3*width)
        projected, proj = g.linear([p], width, width)
        skip = g.residual(projected, start)
        hidden, ffn = g.norm(skip)
        if nodes[a].input[0] != nodes[hidden].output[0]:
            g.fail(a, "FFN input")
        f = g.weights[nodes[b].input[1]].dims[0]
        expanded, wi = g.linear([a], width, f if g.bert else 2*f)
        path = g.ancestors(b, {hidden})
        activation = "Erf" if g.bert else "FastGelu"
        if expanded not in path or not any(nodes[j].op_type == activation for j in path):
            g.fail(b, f"expected {activation} feed-forward path")
        reduced, wo = g.linear([b], f, width)
        end = g.residual(reduced, hidden if g.bert else skip)
        if g.bert:
            an = ffn
            end, ffn = g.norm(end)
        layers.append(Layer(nodes[start].output[0], nodes[end].output[0], qkv, proj, wi, wo,
                            an, ffn, freq, local))
        start = end
    classifier = ()
    if not g.bert:
        final, scale = g.norm(start)
        dense, head = g.linear([matrices[-1]], width, width)
        if g.next(g.next(final, "Gather"), "MatMul") != dense:
            g.fail(dense, "classification input")
        norm, hn = g.norm(g.next(dense, "FastGelu"))
        start = g.next(norm, "Gemm")
        classifier = (*scale, head, *hn, *nodes[start].input[1:])
    if nodes[start].output[0] != graph.output[0].name:
        g.fail(start, "output mismatch")
    return Encoder(emb, initial, width, g.heads, g.epsilon, layers, classifier)
