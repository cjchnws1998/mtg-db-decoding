import math

import cv2

import numpy as np

import torch

from torch import nn

from mtg.data.dataset import IC15, image_files, normalize, read_detection_image, read_reference

from mtg.models.wfem import WFEM

from mtg.utils.metrics import aggregate, evaluate_image

from mtg.utils.official_inference import official_boxes, official_polygons, prepare_official

def prepare_eval_tensor(image, inference):
    if inference.get("normalization") == "official":
        tensor, scale = prepare_official(image, inference["short_side"],
                                         resize_mode=inference.get("resize_mode", "short_side"))
        return tensor.cuda(), scale
    h, w = image.shape[:2]
    stride = inference["stride"]
    scale = inference["short_side"] / min(h, w)
    nh, nw = (math.ceil(dim * scale / stride) * stride for dim in (h, w))
    return normalize(cv2.resize(image, (nw, nh)))[None].cuda(), (w / nw, h / nh)

def evaluate(model, image_path, label_path, inference):
    annotation_format = "totaltext" if label_path.suffix.lower() == ".mat" else "icdar2015"
    image = read_detection_image(image_path, annotation_format)
    if image is None:
        raise ValueError(f"Cannot read {image_path}")
    h, w = image.shape[:2]
    tensor, scale = prepare_eval_tensor(image, inference)
    probability = model(tensor, probability_only=True)[0, 0].cpu().numpy()
    if inference.get("is_output_polygon"):
        boxes = official_polygons(probability, (h, w), inference)
    else:
        boxes = official_boxes(probability, scale, (h, w), box_thresh=inference["box_thresh"])
    polygons, ignored, _ = read_reference(label_path)
    return tensor, aggregate([evaluate_image(polygons, ignored, boxes)]), polygons, ignored

def profile(model, tensor, cfg):
    macs = 0

    def count_haar(module, inputs, _output):
        nonlocal macs
        batch, channels, height, width = inputs[0].shape
        coefficient_count = batch * channels * math.ceil(height / 2) * math.ceil(width / 2) * 4
        macs += 2 * coefficient_count * 4

    def count_conv(module, inputs, output):
        nonlocal macs
        kernel = math.prod(module.kernel_size)
        if isinstance(module, nn.ConvTranspose2d):
            macs += inputs[0].numel() * module.out_channels // module.groups * kernel
        else:
            macs += output.numel() * module.in_channels // module.groups * kernel

    t2p = getattr(model, "t2p", None)
    # The Self-Gate's packed production path never executes threshold layers.
    excluded = set(model.threshold_head.modules()) if getattr(t2p, "guide_from_probability", False) else set()
    hooks = [module.register_forward_hook(count_conv) for module in model.modules()
             if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)) and module not in excluded]
    hooks.extend(module.register_forward_hook(count_haar) for module in model.modules()
                 if isinstance(module, WFEM))
    packed = t2p.packed_inference if t2p is not None else None
    if t2p is not None:
        t2p.packed_inference = False
    try:
        model(tensor, probability_only=True)
    finally:
        if t2p is not None:
            t2p.packed_inference = packed
        for hook in hooks:
            hook.remove()
    for _ in range(cfg["warmup"]):
        model(tensor, probability_only=True)
    torch.cuda.synchronize()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(cfg["iterations"])]
    for start, end in events:
        start.record()
        model(tensor, probability_only=True)
        end.record()
    torch.cuda.synchronize()
    samples = [start.elapsed_time(end) for start, end in events]
    mean_ms = sum(samples) / len(samples)
    params = sum(p.numel() for p in model.parameters())
    threshold_params = sum(p.numel() for p in model.threshold_head.parameters())
    return dict(cuda_forward_ms=mean_ms, cuda_p50_ms=float(np.median(samples)),
                cuda_p95_ms=float(np.percentile(samples, 95)), fps=1000 / mean_ms,
                params_m=params / 1e6, inference_params_m=(params-threshold_params) / 1e6,
                gflops_conv_estimate=2 * macs / 1e9, inference_shape=list(tensor.shape))
