"""Decode the official Total-Text refined train and legacy test MAT files."""
import cv2
import numpy as np
from scipy.io import loadmat
from shapely.geometry import Polygon


def read_image(path):
    # MAT coordinates refer to the original raster. This also handles img651.
    return cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)


def annotation_path(directory, image):
    prefix = "gt_" if directory.name == "Train" else "poly_gt_"
    return directory / f"{prefix}{image.stem}.mat"


def read_annotation(path, *, skipped=None):
    refined = path.name.startswith("gt_")
    rows = loadmat(path)["gt" if refined else "polygt"]
    if rows.ndim != 2 or rows.shape[1] != 6:
        raise ValueError(f"Unexpected Total-Text MAT layout: {path}")
    polygons, ignored, transcriptions = [], [], []
    for index, (_, x, _, y, transcription, orientation) in enumerate(rows, 1):
        points = np.column_stack((x.ravel(), y.ravel())).astype(np.float32)
        text = str(transcription.item()).strip() if transcription.size else ""
        direction = str(orientation.item()).strip() if orientation.size else ""
        ignore = direction == "#" or bool(text and not text.strip("#"))
        shape = Polygon(points) if len(points) >= 3 else None
        if shape is None or not shape.is_valid or not shape.is_simple or shape.area <= 0:
            if skipped is not None:
                skipped.append({"annotation": path.name, "row": index, "ignore": ignore})
            continue
        polygons.append(points)
        ignored.append(ignore)
        transcriptions.append(text)
    return polygons, ignored, transcriptions
