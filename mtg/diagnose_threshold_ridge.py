"""Trace threshold-map ridges along TD500 validation kernel contours."""

import hashlib

import json

def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
