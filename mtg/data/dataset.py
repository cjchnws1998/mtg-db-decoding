from pathlib import Path

import random

import cv2

import numpy as np

import torch

from torch.utils.data import Dataset

from .labels import read_annotation, make_targets

from .td500 import read_td500

def read_reference(path):
    if path.suffix.lower() == ".mat":
        from .totaltext import read_annotation as read_totaltext
        return read_totaltext(path)
    return read_td500(path) if path.suffix.lower() == ".gt" else read_annotation(path)

def reference_path(directory, image, annotation_format="icdar2015"):
    if annotation_format == "totaltext":
        from .totaltext import annotation_path
        return annotation_path(directory, image)
    return (directory / f"{image.stem}.gt" if annotation_format == "td500"
            else directory / f"gt_{image.stem}.txt")

def read_detection_image(path, annotation_format):
    if annotation_format == "totaltext":
        from .totaltext import read_image
        return read_image(path)
    return cv2.imread(str(path))

def image_files(directory):
    return sorted([p for p in Path(directory).iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png')])

def normalize(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    rgb = (rgb - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))

class IC15(Dataset):
    def __init__(self, config, augment=True, limit=None, indices=None):
        self.cfg = config
        label=config.get('label',{})
        self.kernel_options=dict(kernel_mode=label.get('kernel_mode','db'),rho=label.get('rho',.5),kernel_min_area=label.get('kernel_min_area',1.))
        self.residual_reference=label.get('rqh_reference','gt_rectangle')
        self.sass = config.get("sass")
        root = Path(config['root'])
        self.images = image_files(root / config['train_images'])
        if indices is not None:
            self.images = [self.images[i] for i in indices]
        if limit is not None:
            self.images = self.images[:limit]
        self.labels = root / config['train_labels']
        self.augment = augment
        self.replay_flag = None

    def __len__(self):
        return len(self.images)

    def sample(self, index):
        path = self.images[index]
        annotation_format = self.cfg.get("annotation_format", "icdar2015")
        image = read_detection_image(path, annotation_format)
        if image is None:
            raise ValueError(f'Cannot read {path}')
        label = reference_path(self.labels, path, annotation_format)
        if self.cfg.get("tr400_companion_txt") and path.name.startswith("TR400_"):
            polygon_label = label.with_suffix(".txt")
            if polygon_label.is_file():
                label = polygon_label
        polygons, ignored, _ = read_reference(label)
        h, w = image.shape[:2]
        size = self.cfg['size']
        if self.augment:
            if random.random() < .5:
                image = image[:, ::-1].copy()
                polygons = [np.column_stack([w - 1 - p[:, 0], p[:, 1]]) for p in polygons]
                if self.cfg.get('quad_targets',False):polygons=[p[[1,0,3,2]] for p in polygons]
            angle = random.uniform(-self.cfg['rotation'], self.cfg['rotation'])
            matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
            image = cv2.warpAffine(image, matrix, (w, h))
            polygons = [np.c_[p, np.ones(len(p))].dot(matrix.T).astype(np.float32) for p in polygons]
            ignored = [flag or bool((p < 0).any() or (p[:, 0] >= w).any() or (p[:, 1] >= h).any())
                       for p, flag in zip(polygons, ignored)]
            factor = size / min(h, w) * random.uniform(*self.cfg['scale_range'])
        else:
            factor = size / max(h, w)
        nh, nw = max(1, round(h * factor)), max(1, round(w * factor))
        image = cv2.resize(image, (nw, nh))
        polygons = [p * np.array([nw / w, nh / h], np.float32) for p in polygons]
        if self.augment and self.cfg.get('crop_mode','legacy')=='text_preserving':
            from .text_crop import preserving_crop
            image,kept,flags,info=preserving_crop(image,polygons,ignored,size,
                self.cfg.get('crop_max_tries',50),self.cfg.get('crop_min_side_ratio',.1))
            self.last_crop_info=info
            if self.replay_flag is not None and self.replay_flag.item():
                return None, None
            targets=make_targets((size,size),kept,flags,self.cfg['shrink_ratio'],
                                 self.cfg['threshold_min'],self.cfg['threshold_max'],
                                 sass=self.sass, **self.kernel_options)
            if self.cfg.get('quad_targets',False):
                from .quad_labels import targets as make_quad
                targets.update(make_quad((size,size),kept,flags,targets['mask'],self.cfg['shrink_ratio'],self.cfg.get('quad_mode','projective'),self.cfg.get('quad_region','core'),**self.kernel_options,reference=self.residual_reference,return_metadata=self.cfg.get('anchor_metadata',False)))
            return image,targets
        if self.cfg.get('crop_mode','legacy') not in ('legacy','text_preserving'):
            raise ValueError('crop_mode must be legacy or text_preserving')
        padded = np.zeros((max(size, nh), max(size, nw), 3), np.uint8)
        padded[:nh, :nw] = image
        x = random.randint(0, max(nw - size, 0)) if self.augment else 0
        y = random.randint(0, max(nh - size, 0)) if self.augment else 0
        if self.replay_flag is not None and self.replay_flag.item():
            return None, None
        image = padded[y:y + size, x:x + size].copy()
        kept, flags = [], []
        for p, ignore in zip(polygons, ignored):
            p = p - [x, y]
            if p[:, 0].max() < 0 or p[:, 1].max() < 0 or p[:, 0].min() >= size or p[:, 1].min() >= size:
                continue
            # Partially cropped/rotated text is ignored, never treated as a full positive.
            partial = (p < 0).any() or (p >= size).any()
            kept.append(p.astype(np.float32))
            flags.append(ignore or bool(partial))
        targets = make_targets((size, size), kept, flags, self.cfg['shrink_ratio'],
                               self.cfg['threshold_min'], self.cfg['threshold_max'],
                               sass=self.sass, **self.kernel_options)
        if self.cfg.get('quad_targets',False):
            from .quad_labels import targets as make_quad
            targets.update(make_quad((size,size),kept,flags,targets['mask'],self.cfg['shrink_ratio'],self.cfg.get('quad_mode','projective'),self.cfg.get('quad_region','core'),**self.kernel_options,reference=self.residual_reference,return_metadata=self.cfg.get('anchor_metadata',False)))
        return image, targets

    def __getitem__(self, index):
        image, targets = self.sample(index)
        if image is None:
            return 0
        tensor=normalize(image)
        if self.cfg.get('normalization')=='official':
            x=(image.astype(np.float32)-np.array([122.67891434,116.66876762,104.00698793],np.float32))/255
            tensor=torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1)))
        return tensor, {k: torch.from_numpy(v if k.startswith('quad_') else v[None]) for k, v in targets.items()}
