import json

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


REPO = "answerdotai/ModernBERT-base"
BATCHES = [
    ["hello", "", "é\t世界", "[MASK][PAD]", "a\u061db", "\u0628\u08ca\u064e",
     "a\u0301\u0378\u0323", "a\u0301[MASK]\u0323", "\U000105d2\u0307"],
    ["[MASK]", "[MASK][MASK]", "[MASK][MASK]", "a \t[MASK] [MASK]", "a \t[MASK] [MASK]", "[UNK][UNK]"],
    [" a" * 255],
    ["a" + "\u0301" * 30 + "\u0323"],
]


def verify(data, path, tokenizer, compare, work):
    t = Tokenizer.from_file(str(tokenizer))
    t.enable_padding(pad_id=50283, pad_token="[PAD]")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    peak = 0.0
    for i, (batch, line) in enumerate(zip(BATCHES, data.splitlines(), strict=True)):
        inputs, shape = json.loads(line)
        rows = t.encode_batch(batch)
        feed = {}
        for key, field, attr in (("input_ids", "InputIds", "ids"),
                                 ("attention_mask", "AttentionMask", "attention_mask")):
            expected = np.array([getattr(row, attr) for row in rows], dtype=np.int64)
            np.testing.assert_equal(inputs[field], dict(Shape=list(expected.shape), Data=expected.ravel().tolist()))
            feed[key] = expected
        logits, = session.run(None, feed)
        values = np.fromfile(work / f"logits{i}", dtype="<f4")
        peak = max(peak, compare(dict(Shape=shape, Data=values), logits))
    return peak
