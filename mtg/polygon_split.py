"""Project-specific polygon reconstruction of M children."""
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from mtg.ic15_split_postprocess import Candidate,Components,THRESHOLDS
from mtg.utils.official_inference import mini_box

class PolygonComponents(Components):
    """Use the same split masks and nearest assignment, then keep polygon geometry."""
    def __init__(self, prob, with_labels, inference):
        super().__init__(prob, with_labels)
        self.inference = inference

    def polygon(self, contour, parent, values):
        epsilon = self.inference["approx_epsilon_ratio"] * cv2.arcLength(contour, True)
        points = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
        return Candidate(points, 0., parent, values)

    def split(self, parent, a_min):
        crop, mask, x, y = self.patch(parent)
        area = self.stats[parent, cv2.CC_STAT_AREA]
        if area < 2:
            return None
        for tau in THRESHOLDS:
            count, seeds, stats, _ = cv2.connectedComponentsWithStats(
                np.uint8(mask & (crop > tau)), connectivity=8)
            if count < 3 or np.any(stats[1:, cv2.CC_STAT_AREA] < a_min * area):
                continue
            seed_boxes = [mini_box(np.column_stack(np.where(seeds == i)[::-1])) for i in range(1, count)]
            if any(side < 2 for _, side in seed_boxes):
                continue
            nearest = distance_transform_edt(seeds == 0, return_distances=False, return_indices=True)
            assignment = seeds[tuple(nearest)]
            children = []
            for i in range(1, count):
                child = mask & (assignment == i)
                contours, _ = cv2.findContours(np.uint8(child), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
                                               offset=(x, y))
                # Keep the outer boundary containing the connected high-threshold seed.
                sy, sx = np.argwhere(seeds == i)[0]
                contour = next(c for c in contours if cv2.pointPolygonTest(c, (float(sx+x), float(sy+y)), False) >= 0)
                children.append(self.polygon(contour, parent, crop[child]))
            return children, tau
        return None

    def candidates(self, a_min=None, require_values=True):
        results, splits, considered = [], {}, set()
        for contour, parent in zip(self.contours, self.ids):
            if a_min is not None:
                if parent in splits:
                    continue
                if parent not in considered:
                    considered.add(parent)
                    split = self.split(parent, a_min)
                    if split is not None:
                        children, tau = split
                        splits[parent] = (tau, len(children))
                        results.extend(children)
                        continue
            values = None
            if require_values:
                crop, mask, _, _ = self.patch(parent)
                values = crop[mask]
            results.append(self.polygon(contour, parent, values))
        return results, splits
