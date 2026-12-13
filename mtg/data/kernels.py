"""DB polygon kernels and inward-offset quadrilateral kernels before rasterization."""

import cv2

import numpy as np

from .geometry import valid_polygon,offset,fill

def kernel_polygons(points,shrink_ratio=.4,mode='db',rho=.5,min_area=1.):
    if mode not in ('db','aniso'):raise ValueError(mode)
    p=np.asarray(points,np.float64).reshape(-1,2);polygon=valid_polygon(p)
    distance=polygon.area*(1-shrink_ratio**2)/polygon.length
    if mode=='db':return offset(points,-distance)
    if len(p)!=4:raise ValueError('Anisotropic kernels require a quadrilateral')
    if not 0<rho<=1 or min_area<0:raise ValueError('Invalid anisotropic kernel settings')
    try:
        if not cv2.isContourConvex(p.astype(np.float32)):raise ValueError('GT is not convex')
        edges=np.roll(p,-1,axis=0)-p;lengths=np.linalg.norm(edges,axis=1)
        if lengths.min()<1e-8:raise ValueError('Degenerate edge')
        signed=np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1))
        normals=np.column_stack([-edges[:,1],edges[:,0]])/lengths[:,None]
        if signed<0:normals=-normals
        height=(lengths[1]+lengths[3])/2
        dh=min(distance,(1-rho)*height/2)
        rhs=(normals*p).sum(1)+np.array([dh,distance,dh,distance])
        result=[]
        for i in range(4):
            a=normals[[i-1,i]];b=rhs[[i-1,i]]
            if abs(np.linalg.det(a))<1e-10:raise ValueError('Parallel adjacent edges')
            result.append(np.linalg.solve(a,b))
        q=np.asarray(result,np.float32)
        if not cv2.isContourConvex(q) or valid_polygon(q).area<min_area:raise ValueError('Small or nonconvex kernel')
        if np.any(q.astype(np.float64)@normals.T<rhs[None]-1e-4):raise ValueError('Empty inward halfplane intersection')
        return [q]
    except (ValueError,np.linalg.LinAlgError):return offset(points,-distance)
