"""Checkpoint loading, dataset access, and the locked decoding paths."""

import hashlib
import json
from pathlib import Path

import cv2
import torch
import yaml

from mtg.data.dataset import image_files, read_detection_image, read_reference, reference_path
from mtg.final_mean_supplement import polygon_decode
from mtg.mean_lazy_reviewer import ContourPrepared
from mtg.models.dbnet import DBNet
from mtg.models.self_gate import SelfGateT2P
from mtg.models.t2p import T2P
from mtg.reviewer_supplement import gate, official_model
from mtg.smoke import prepare_eval_tensor
from mtg.validate_locked_postprocess import postprocess

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "configs/models.json").read_text())
BASE = {"ic15": (.55, 1.2), "totaltext": (.60, 1.6), "td500": (.45, 1.4)}
THETA = .3911
AREAS = (.05, .10, .15, .20)
EXCLUDED = {"IMG_0158.JPG", "IMG_0462.JPG", "IMG_2099.JPG"}


def setting(dataset, score="rect"):
    s, u = BASE[dataset]
    return dict(box_thresh=s, unclip_ratio=u, score=score, a_min=None)


def load_config(name, data_root=None):
    config = yaml.safe_load((ROOT / MANIFEST[name]["config"]).read_text())
    if data_root is not None:
        config["data"]["root"] = data_root
    return config


def setup():
    from mtg.utils.common import seed_all
    seed_all(42)
    cv2.setNumThreads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def load_detector(name, path, verify=True):
    if name not in MANIFEST:
        return official_model(path, name)[0]
    rec = MANIFEST[name]
    if verify and hashlib.sha256(path.read_bytes()).hexdigest() != rec["sha256"]:
        raise ValueError(f"Checkpoint digest does not match the archived {name} run")
    model = DBNet(pretrained=False, dcn=True, dcn_conv1=False, use_asf=True)
    channels = model.threshold_head[-1].in_channels
    if rec["head"] == "PG":
        model.t2p = SelfGateT2P(channels)
    elif rec["head"] == "TBG":
        model.t2p = T2P(channels)
    state = torch.load(path, weights_only=True, map_location="cpu")
    model.load_state_dict(state["model"], strict=True)
    return model.cuda().eval()


def cases(config, dataset, split):
    data = config["data"]
    root = Path(data["root"])
    mode = data.get("annotation_format", "icdar2015")
    folder = "train" if split == "val" else "test"
    image_dir, label_dir = (root / data[f"{folder}_{k}"] for k in ("images", "labels"))
    if split == "val":
        lock = ROOT / "splits" / data["split"]
        if "split_sha256" in data and hashlib.sha256(lock.read_bytes()).hexdigest() != data["split_sha256"]:
            raise ValueError("Validation split hash mismatch")
        paths = [image_dir / name for name in json.loads(lock.read_text())["val"]]
    else:
        paths = image_files(image_dir)
        if dataset == "td500":
            paths = [p for p in paths if p.name.upper() not in EXCLUDED]
    expected = {"ic15": (100, 500), "totaltext": (155, 300), "td500": (30, 197)}[dataset]
    if len(paths) != expected[split == "test"]:
        raise ValueError(f"Unexpected {dataset}/{split} image count: {len(paths)}")
    return [(p, reference_path(label_dir, p, mode), mode) for p in paths]


def image_tensor(case, inference):
    path, _, mode = case
    image = read_detection_image(path, mode)
    if image is None:
        raise ValueError(f"Cannot read {path.name}")
    tensor, scale = prepare_eval_tensor(image, inference)
    return image, tensor, scale


def baseline(p, shape, inference, cfg):
    return postprocess(p, shape, inference, cfg)[0]


def method(p, t, shape, inference, cfg, area=.10, feature="T_mean", cut=THETA, frame=None):
    if inference.get("is_output_polygon"):
        if feature != "T_mean":
            raise ValueError("Polygon output uses T_mean only")
        return polygon_decode(p, t, shape, inference, cfg, area, cut), 0
    frame = ContourPrepared(p) if frame is None else frame
    decisions = None if feature is None else gate(frame.decisions(area, t, feature), cut)
    return frame.boxes(area, decisions, cfg, shape)


def truth(case):
    return read_reference(case[1])
