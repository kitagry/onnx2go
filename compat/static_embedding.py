import json

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

REPO = "hotchpotch/static-embedding-japanese"
MARKS = "\u0334" * 31
BATCHES = [
    [""],
    ["🍣<UNK>猫", "🍣<unk>猫", "<unk><UNK>🍣<unk>", "🍣<UNK> <UNK>猫", "🍣＜ｕｎｋ＞猫"],
    ["か" + "\u0334" * n + "\u3099" for n in (28, 29, 30, 31, 60, 61)],
    ["東か" + MARKS + "\u3099京", "か" + MARKS + "\u034f\u3099", "ｶ" + MARKS + "ﾞ",
     "A[unused65]か" + MARKS + "\u3099<s>", "か\x01" + MARKS + "\u3099", "＜ｓ＞か" + MARKS + "\u3099"],
    ["", "日本語", "Go 1.27で検索", ""],
    ["猫の写真", "犬", "写真を撮る猫", "ラーメン"],
    ["i", "ＡＢＣ", "あ" * 1024, "猫", "㍿", "が", "[unused65]猫", "İ", "A\rB", "🍣😆", ""],
    ["東京", "東京", "東京", ""],
    ["㋿元年", "令和元年", "㍻", "明治㍻㋿元年", "㍿㋿<mask>", "A㋿㍻猫"],
]


def verify(output, path, tokenizer, compare):
    tok = Tokenizer.from_file(str(tokenizer))
    tok.enable_padding(pad_id=1, pad_token="<pad>")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    error = 0
    for texts, (inputs, raw, search) in zip(BATCHES, json.loads(output), strict=True):
        encoded = tok.encode_batch(texts, add_special_tokens=False)
        ids = np.array([row.ids for row in encoded], dtype=np.int64)
        masks = np.array([row.attention_mask for row in encoded], dtype=np.int64)
        for key, data in (("InputIds", ids), ("AttentionMask", masks)):
            np.testing.assert_equal(inputs[key]["Shape"], list(data.shape))
            np.testing.assert_equal(inputs[key]["Data"], data.flatten().tolist())
        expected, = session.run(None, {"input_ids": ids, "attention_mask": masks})
        error = max(error, compare(raw, expected))
        if len(texts) > 1:
            norms = np.linalg.norm(expected, axis=1, keepdims=True)
            vectors = np.divide(expected, norms, out=np.zeros_like(expected), where=norms != 0)
            scores = vectors[1:] @ vectors[0]
            np.testing.assert_allclose(search["Embeddings"], vectors, atol=1e-5, rtol=1e-4)
            np.testing.assert_allclose(search["Scores"], scores, atol=1e-5, rtol=1e-4)
            np.testing.assert_equal(search["Order"], np.argsort(-scores, kind="stable").tolist())
    return error
