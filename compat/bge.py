import json

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


PREFIX = "Represent this sentence for searching relevant passages: "
REQUESTS = [
    dict(Query="capital of France?", Docs=["Cats sleep.", "Paris is the capital of France."]),
    dict(Query="Café", Docs=["", "é\t世界", "[PAD][MASK] 👩‍💻", "a" * 101,
                             "가" * 17, "ß" * 51, "ß" * 100, "ß" * 101, "ß" * 99 + "é", "ß" * 100 + "é"]),
    dict(Query="a " * 520, Docs=["cat " * 510]),
    dict(Query="retrieval", Docs=["가" * 17, "a " * 512, "A test document for retrieval.", "cat",
                                  "가" * 16, "가" * 18, "가" * 19, "Café on the street."]),
    dict(Query="車", Docs=["車", "車", "a車b", "a車b", "車車駅", "車車駅", "神", "神", "Ａ①"]),
    dict(Query="北", Docs=["北", "北", "a北b", "a北b", "丽", "丽", "Ａ😀", "Ａ😀車", "😀Ａ北", "end北"]),
    dict(Query="a\u061db", Docs=[f"a{c}b" for c in "\u061d\u07fd\U0002b820\u0890\u2e55\u2e56\u2e5d\u1734\u166d\U000111c9"]),
    dict(Query="word boundaries", Docs=[" a\u061db ", "a \u061d b", "a\u061d\u07fdb", "a\u166d\u166db",
                                        "a\u1734\U0001171eb", "[CLS]\u061d[SEP]", "a\u166d[MASK]b", "\u061d.a",
                                        "a\u0890", "\U0002b820b"]),
    dict(Query="length", Docs=["ß" * n + c for c in "\u061d\u1734\u166d" for n in (99, 100, 101)]),
]


def verify(data, path, tokenizer, compare):
    t = Tokenizer.from_file(str(tokenizer))
    t.enable_padding()
    t.enable_truncation(512)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    peak = 0.0
    for q, line in zip(REQUESTS, data.splitlines(), strict=True):
        inputs, raw, result = json.loads(line)
        rows = t.encode_batch([PREFIX + q["Query"], *q["Docs"]])
        feed = {}
        for key, field, attr in (("input_ids", "InputIds", "ids"),
                                 ("attention_mask", "AttentionMask", "attention_mask"),
                                 ("token_type_ids", "TokenTypeIds", "type_ids")):
            expected = np.array([getattr(row, attr) for row in rows], dtype=np.int64)
            np.testing.assert_equal(inputs[field]["Shape"], list(expected.shape))
            np.testing.assert_equal(inputs[field]["Data"], expected.ravel().tolist())
            feed[key] = expected
        hidden, = session.run(None, feed)
        peak = max(peak, compare(raw, hidden))
        cls = hidden[:, 0, :]
        vectors = cls / np.linalg.norm(cls, axis=1, keepdims=True)
        scores = vectors[1:] @ vectors[0]
        for key, expected in (("Embeddings", vectors), ("Scores", scores)):
            np.testing.assert_allclose(result[key], expected, atol=1e-5, rtol=1e-4)
        np.testing.assert_equal(result["Order"], np.argsort(-scores, stable=True).tolist())
    return peak
