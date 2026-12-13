import cv2
import numpy as np
import pyclipper
from shapely.geometry import Polygon


def offset(points, distance):
    """Subpixel round-join Clipper offset; returns all disconnected components."""
    scale = 1024.0
    path = np.rint(np.asarray(points) * scale).astype(np.int64).tolist()
    pc = pyclipper.PyclipperOffset()
    pc.AddPath(path, pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    return [np.asarray(p, np.float32) / scale for p in pc.Execute(distance * scale) if len(p) >= 3]


def valid_polygon(points):
    polygon = Polygon(points)
    if not polygon.is_valid or polygon.is_empty or polygon.area <= 0:
        raise ValueError('Invalid/nonpositive-area polygon')
    return polygon


def fill(canvas, polygons, value):
    for p in polygons:
        cv2.fillPoly(canvas, [np.rint(p).astype(np.int32)], value)
