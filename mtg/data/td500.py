"""MSRA-TD500 native index/difficult/x/y/w/h/radian annotations."""
from pathlib import Path
import math
import numpy as np
from .geometry import valid_polygon


def rotated_quad(x,y,width,height,theta):
    if width<=0 or height<=0:raise ValueError('Nonpositive TD500 extent')
    center=np.array([x+width/2,y+height/2],np.float64)
    local=np.array([[-width/2,-height/2],[width/2,-height/2],[width/2,height/2],[-width/2,height/2]],np.float64)
    c,s=math.cos(theta),math.sin(theta)
    q=local@np.array([[c,s],[-s,c]])+center
    # Clockwise in image coordinates; choose the top-left (minimum x+y) start.
    start=min(range(4),key=lambda i:(q[i].sum(),q[i,1],q[i,0]))
    q=np.roll(q,-start,axis=0).astype(np.float32);valid_polygon(q)
    return q


def read_td500(path):
    polygons=[];ignored=[];texts=[]
    for n,line in enumerate(Path(path).read_text(encoding='utf-8-sig').splitlines(),1):
        if not line.strip():continue
        values=line.split()
        if len(values)!=7:raise ValueError(f'{path}:{n}: expected7 fields')
        index,difficulty=map(int,values[:2]);x,y,w,h,angle=map(float,values[2:])
        if difficulty not in [0,1]:raise ValueError('Unknown TD500 difficult flag')
        polygons.append(rotated_quad(x,y,w,h,angle));ignored.append(bool(difficulty));texts.append('###' if difficulty else f'instance_{index}')
    return polygons,ignored,texts


def td500_input_shape(image_shape,height=736):
    h,w=image_shape[:2]
    return height,int(math.ceil(w*height/h/32)*32)


def official_gap_crop(image,polygons,ignored,size=640,max_tries=10):
    """DB RandomCropData selection and fit/pad using NumPy, without imgaug."""
    import cv2
    h,w=image.shape[:2];occupied_x=np.zeros(w,np.uint8);occupied_y=np.zeros(h,np.uint8)
    for q,flag in zip(polygons,ignored):
        if flag:continue
        p=np.round(q).astype(np.int32)
        occupied_x[p[:,0].min():p[:,0].max()]=1
        occupied_y[p[:,1].min():p[:,1].max()]=1
    xs=np.where(occupied_x==0)[0];ys=np.where(occupied_y==0)[0]
    def regions(axis):
        result=[];start=0
        for i in range(1,len(axis)):
            if axis[i]!=axis[i-1]+1:result.append(axis[start:i]);start=i
        # Preserve the official crop code's region partition convention.
        return result
    def pick(axis,parts,length):
        if len(parts)>1:values=[int(np.random.choice(parts[j])) for j in np.random.choice(len(parts),2)]
        else:values=np.random.choice(axis,2)
        return np.clip([min(values),max(values)],0,length-1)
    def outside(q,x,y,cw,ch):return q[:,0].max()<x or q[:,0].min()>x+cw or q[:,1].max()<y or q[:,1].min()>y+ch
    crop=(0,0,w,h)
    if len(xs) and len(ys):
        xp,yp=regions(xs),regions(ys)
        for _ in range(max_tries):
            x0,x1=pick(xs,xp,w);y0,y1=pick(ys,yp,h)
            if x1-x0<.1*w or y1-y0<.1*h:continue
            if any(not flag and not outside(q,x0,y0,x1-x0,y1-y0) for q,flag in zip(polygons,ignored)):
                crop=(int(x0),int(y0),int(x1-x0),int(y1-y0));break
    x,y,cw,ch=crop;scale=min(size/cw,size/ch);nh,nw=int(ch*scale),int(cw*scale)
    canvas=np.zeros((size,size,3),image.dtype);canvas[:nh,:nw]=cv2.resize(image[y:y+ch,x:x+cw],(nw,nh))
    kept=[];flags=[]
    for q,flag in zip(polygons,ignored):
        q=(np.asarray(q)-[x,y])*scale
        if not outside(q,0,0,nw,nh):kept.append(q.astype(np.float32));flags.append(flag)
    return canvas,kept,flags


class TD500Dataset:
    def __init__(self,config,quad_head='none'):
        from .dataset import image_files
        self.cfg=config;self.quad_head=quad_head
        self.images=image_files(Path(config['data']['root'])/'train')

    def __len__(self):return len(self.images)

    def sample(self,index):
        import cv2
        path=self.images[index];image=cv2.imread(str(path));polygons,ignored,_=read_td500(path.with_suffix('.gt'));h,w=image.shape[:2]
        if np.random.rand()<.5:
            from .quad_labels import flip_quad
            image=image[:,::-1].copy();polygons=[flip_quad(q,w) for q in polygons]
        angle=np.random.uniform(-10,10);matrix=cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2),angle,1)
        # imgaug Affine default is order1, constant zero border, keep original size.
        image=cv2.warpAffine(image,matrix,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        polygons=[cv2.transform(q[None],matrix)[0] for q in polygons]
        scale=np.random.uniform(.5,3.);nh,nw=max(1,int(np.round(h*scale))),max(1,int(np.round(w*scale)))
        image=cv2.resize(image,(nw,nh));polygons=[q*np.array([nw/w,nh/h],np.float32) for q in polygons]
        return official_gap_crop(image,polygons,ignored,640,10)

    def __getitem__(self,index):
        import torch
        from .labels import make_targets
        from .quad_labels import targets
        image,polygons,ignored=self.sample(index)
        label=make_targets((640,640),polygons,ignored)
        if self.quad_head!='none':
            label.update(targets((640,640),polygons,ignored,label['mask'],mode=self.quad_head,reference='decoded_kernel',return_metadata=self.cfg['data'].get('anchor_metadata',False)))
        x=(image.astype(np.float32)-np.array([122.67891434,116.66876762,104.00698793],np.float32))/255
        return torch.from_numpy(x.transpose(2,0,1).copy()),{k:torch.from_numpy(v if k.startswith('quad_') else v[None]) for k,v in label.items()}
