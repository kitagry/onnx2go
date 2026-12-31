import json
import os
import sys

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


def make_tokenizer(prefix):
    tokenizer = Tokenizer.from_file(os.environ[prefix+"TOKENIZER"])
    if prefix:
        tokenizer.enable_truncation(max_length=128 if prefix == "MINILM_" else 512)
        tokenizer.enable_padding(pad_id=tokenizer.token_to_id("<pad>"))
    else:
        tokenizer.enable_truncation(max_length=256, strategy="longest_first")
        tokenizer.enable_padding(pad_id=3)
    return tokenizer


def encode(tokenizer, request, prefix):
    if prefix:
        if prefix == "MINILM_":
            pairs = [request["Query"], *request["Docs"]]
        else:
            pairs = ["query: "+request["Query"]] + ["passage: "+d for d in request["Docs"]]
    else:
        pairs = [(request["Query"], doc) for doc in request["Docs"]]
    rows = tokenizer.encode_batch(pairs)
    ids = np.asarray([row.ids for row in rows], dtype=np.int64)
    mask = np.asarray([row.attention_mask for row in rows], dtype=np.int64)
    feed = {"input_ids": ids, "attention_mask": mask}
    if prefix:
        feed["token_type_ids"] = np.asarray([row.type_ids for row in rows], dtype=np.int64)
    return feed


def make_session(prefix, threads):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(os.environ[prefix+"MODEL"], options, providers=["CPUExecutionProvider"])


def infer(session, feed, result=None):
    if "token_type_ids" in feed:
        mask = feed["attention_mask"]
        hidden, = session.run(["last_hidden_state"], feed)
        vectors = (hidden * mask[..., None].astype(np.float32)).sum(1)
        vectors /= mask.sum(1, keepdims=True)
        if result is not None:
            result["Mean"] = vectors.tolist()
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors
    logits, = session.run(["logits"], feed)
    return logits.ravel()


def reference(request, e5=False, mini=False):
    prefix = "MINILM_" if mini else "E5_" if e5 else ""
    feed = encode(make_tokenizer(prefix), request, prefix)
    ids, mask = feed["input_ids"], feed["attention_mask"]
    if prefix and "holes" in sys.argv[2:]:
        mask[0, 0] = mask[1, 1] = 0
    result = {"IDs": ids.ravel().tolist(), "Mask": mask.ravel().tolist()}
    values = infer(make_session(prefix, 1), feed, result if mini else None)
    if prefix:
        vectors = values
        scores = np.sum(vectors[1:] * vectors[0], axis=1)
        result.update(Embeddings=vectors.tolist(), Scores=scores.tolist(),
                      Order=np.argsort(-scores, kind="stable").tolist())
    else:
        result["Logits"] = values.tolist()
    return result


if __name__ == "__main__":
    json.dump(reference(json.load(sys.stdin), sys.argv[1:2] == ["e5"], sys.argv[1:2] == ["minilm"]), sys.stdout, allow_nan=False)
