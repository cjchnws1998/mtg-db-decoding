"""Benchmark corresponding Strong checkpoints in alternating CUDA FP32 pairs."""

import hashlib

import json

import torch

from mtg.audit import RESULTS

from mtg.author_dbnetpp import load_author_r18

def load_member(run, cfg, role):
    report = "official_test.json" if role == "best" else "official_test_last.json"
    result = json.loads((run / report).read_text(encoding="utf-8"))
    path = run / f"{role}.pt"
    assert result["checkpoint_role"] == role
    assert result["test_images"] == cfg["data"]["official_test_images_count"]
    assert result["checkpoint_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    model_cfg = cfg["model"]
    author = RESULTS.parents[1] / model_cfg["author_checkpoint"]
    model, _ = load_author_r18(author, wfem=model_cfg["wfem"], strip_asf=model_cfg["strip_asf"],
                               t2p=bool(model_cfg.get("t2p_alpha")),
                               t2p_mechanism=model_cfg.get("t2p_mechanism", "multiply"))
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["model"], strict=True)
    return model.cuda().eval(), result
