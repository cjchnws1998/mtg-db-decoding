"""Call external representer geometry through the experiment's array interface."""
import cv2
import numpy as np
import torch
from mtg.upstream import representer
from mtg.data.geometry import valid_polygon


def mini_box(contour):
    points,side=representer().get_mini_boxes(np.asarray(contour,np.float32))
    return np.asarray(points,np.float32),side


def prepare_official(image,short_side=736,fixed_width=None,resize_mode="short_side"):
    shape=np.array(image.shape[:2])
    factor=short_side/(shape[0] if resize_mode=="height" else shape.min())
    height,width=(np.ceil(shape*factor/32).astype(int)*32).tolist()
    if fixed_width:
        height,width=short_side,fixed_width
    resized=cv2.resize(image,(width,height)).astype(np.float32)
    normalized=(resized-np.array([122.67891434,116.66876762,104.00698793],np.float32))/255
    return torch.from_numpy(normalized.transpose(2,0,1).copy())[None],(shape[1]/width,shape[0]/height)


def restore_box(box,map_shape,original_shape,flipped=False):
    points=np.array(box,copy=True)
    if flipped:
        points[:,0]=map_shape[1]-1-points[:,0]
    scale=np.array(original_shape[::-1])/np.array(map_shape[::-1])
    return np.minimum(np.maximum(np.round(points*scale),0),np.array(original_shape[::-1]))


def official_boxes(probability,scale,original_shape,box_thresh=.55,**options):
    from mtg.ic15_split_postprocess import decode
    return decode(probability,original_shape,dict(score="rect",box_thresh=box_thresh,unclip_ratio=1.5,a_min=None))[0]


def official_polygons(probability,original_shape,cfg):
    decoder=representer()
    decoder.box_thresh=cfg["box_thresh"]
    # Upstream polygon expansion has a fixed default; override via a wrapper.
    expand=decoder.unclip
    decoder.unclip=lambda points,unclip_ratio=2.:expand(points,unclip_ratio=cfg["unclip_ratio"])
    polygons,_=decoder.polygons_from_bitmap(torch.from_numpy(probability)[None],
                       torch.from_numpy(probability>.30)[None],original_shape[1],original_shape[0])
    result=[]
    for polygon in polygons:
        try:
            valid_polygon(polygon)
            result.append(np.asarray(polygon,np.float32))
        except ValueError:
            pass
    return result
