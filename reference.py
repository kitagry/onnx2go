import json
import os
import sys

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


def reference(request):
    tokenizer = Tokenizer.from_file(os.environ["TOKENIZER"])
    tokenizer.enable_truncation(max_length=256, strategy="longest_first")
    tokenizer.enable_padding(pad_id=3)
    pairs = [(request["Query"], doc) for doc in request["Docs"]]
    rows = tokenizer.encode_batch(pairs)
    ids = np.asarray([row.ids for row in rows], dtype=np.int64)
    mask = np.asarray([row.attention_mask for row in rows], dtype=np.int64)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(os.environ["MODEL"], options, providers=["CPUExecutionProvider"])
    logits, = session.run(["logits"], {"input_ids": ids, "attention_mask": mask})
    return {"IDs": ids.ravel().tolist(), "Mask": mask.ravel().tolist(),
            "Logits": logits.ravel().tolist()}


if __name__ == "__main__":
    json.dump(reference(json.load(sys.stdin)), sys.stdout, allow_nan=False)
