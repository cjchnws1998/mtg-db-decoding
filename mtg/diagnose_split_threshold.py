"""Measure threshold-map evidence on locked validation split interfaces."""

import cv2

import numpy as np

from scipy.ndimage import distance_transform_edt

from mtg.diagnose_ic15_misses import RUNS, font, heat_rgb

from mtg.validate_locked_postprocess import MEMBERS, OUT as VALIDATION, metadata, write_csv

from mtg.utils.official_inference import mini_box

DATA = {"ic15": [*RUNS.values(), *MEMBERS["ic15"]], "totaltext": MEMBERS["totaltext"]}

FEATURES = ("T_max", "T_mean", "T_p90", "P_min", "P_relative_depth", "gap_height_ratio")

NEIGHBORS = ((0, 1), (1, 0), (1, 1), (1, -1))

def seed_mask(frame, parent, tau):
    p, mask, _, _ = frame.patch(parent)
    _, seeds, _, _ = cv2.connectedComponentsWithStats(np.uint8(mask & (p > tau)), connectivity=8)
    nearest = distance_transform_edt(seeds == 0, return_distances=False, return_indices=True)
    assigned = np.where(mask, seeds[tuple(nearest)], 0)
    return seeds, assigned

def interfaces(seeds, assigned):
    """Both low-threshold sides of an 8-neighbor nearest-seed interface."""
    h, w = assigned.shape
    result = {}
    ids = np.arange(h*w).reshape(h, w)
    for dy, dx in NEIGHBORS:
        a = (slice(0, h-dy), slice(max(-dx, 0), w-max(dx, 0)))
        b = (slice(dy, h), slice(max(dx, 0), w-max(-dx, 0)))
        a_labels, b_labels = assigned[a], assigned[b]
        adjacent = (a_labels > 0) & (b_labels > 0) & (a_labels != b_labels)
        left, right = np.minimum(a_labels, b_labels), np.maximum(a_labels, b_labels)
        for pair in np.unique(np.column_stack((left[adjacent], right[adjacent])), axis=0):
            first, second = map(int, pair)
            here = adjacent & (left == first) & (right == second)
            pixels = result.setdefault((first, second), set())
            pixels.update(ids[a][here & (seeds[a] == 0)].tolist())
            pixels.update(ids[b][here & (seeds[b] == 0)].tolist())
    return {pair: np.unravel_index(sorted(pixels), (h, w)) for pair, pixels in sorted(result.items()) if pixels}

def gt_overlaps(gt, ignored, scale, assigned, x, y, children):
    """Count rasterized valid GT pixel overlap with each reconstructed child."""
    h, w = assigned.shape
    overlap = np.zeros((children, len(gt)), np.int64)
    for index, (polygon, ignore) in enumerate(zip(gt, ignored)):
        if ignore:
            continue
        points = polygon / np.asarray(scale) - (x, y)
        lo, hi = points.min(0), points.max(0)
        if hi[0] < 0 or hi[1] < 0 or lo[0] > w-1 or lo[1] > h-1:
            continue
        raster = np.zeros((h, w), np.uint8)
        cv2.fillPoly(raster, [np.rint(points*16).astype(np.int32)], 1, shift=4)
        overlap[:, index] = np.bincount(assigned[raster != 0], minlength=children+1)[1:]
    result = {}
    for child in range(1, children+1):
        counts = overlap[child-1]
        top = int(counts.max(initial=0))
        best = np.flatnonzero(counts == top) if top else []
        idx = int(best[0]) if len(best) == 1 else None
        result[child] = (idx, top)
    return result

def feature_rows(p, t, frame, a_min, gt, ignored, scale):
    parents = 0
    for parent in dict.fromkeys(frame.ids):
        decision = frame.split(parent, a_min)
        if decision is None:
            continue
        parents += 1
        children, tau = decision
        seeds, assigned = seed_mask(frame, parent, tau)
        patch, mask, x, y = frame.patch(parent)
        for i, candidate in enumerate(children, start=1):
            assert np.array_equal(patch[assigned == i], candidate.values)
        roi_t = t[y:y+mask.shape[0], x:x+mask.shape[1]]
        rect, height = mini_box(np.column_stack(np.where(mask)[::-1]))
        edges = np.roll(rect, -1, axis=0) - rect
        axis = edges[np.argmax(np.linalg.norm(edges, axis=1))]
        axis = axis / np.linalg.norm(axis)
        ids = gt_overlaps(gt, ignored, scale, assigned, x, y, len(children))
        sides = {}
        for (a, b), (yy, xx) in interfaces(seeds, assigned).items():
            for i in (a, b):
                if i not in sides:
                    sides[i] = distance_transform_edt(seeds != i, return_distances=False, return_indices=True)
            an, bn = (sides[i][:, yy, xx][::-1].T for i in (a,b))
            separation = np.abs((bn-an) @ axis)
            # Project nearest seed-pixel center spacing and remove one pixel footprint.
            gap = float(np.median(np.maximum(separation - np.abs(axis).sum(), 0)))
            av, bv = ids[a], ids[b]
            label = "uncertain" if av[0] is None or bv[0] is None else ("wrong" if av[0] == bv[0] else "correct")
            tp, pp = roi_t[yy, xx], patch[yy, xx]
            pmin = float(pp.min())
            denominator = min(float(np.median(children[i-1].values)) for i in (a,b))
            row = dict(parent=parent, tau=tau, a_min=a_min, n_children=len(children), child_a=a, child_b=b,
                       gt_a=av[0], gt_b=bv[0], overlap_a_px=av[1], overlap_b_px=bv[1], label=label,
                       boundary_px=len(yy), T_max=float(tp.max()), T_mean=float(tp.mean(dtype=np.float64)),
                       T_p90=float(np.quantile(tp,.9)), P_min=pmin, P_relative_depth=1-pmin/denominator,
                       gap_px=gap, text_height_px=float(height), gap_height_ratio=gap/height)
            yield row, (x, y, yy, xx, mask, seeds, assigned), parents
    yield None, None, parents
