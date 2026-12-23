"""Survey-terrain feature recipe: elevation, slope, aspect vector and a geometric
exposure proxy computed from a DTM and its observed-support mask.

Self-contained: depends only on numpy/scipy, with no detector or other project
dependencies.  All arrays are y-ascending (row 0 = southern edge)."""
import numpy as np
from scipy import ndimage as ndi


def terrain_features(z, observed, resolution, distances):
    """Y ascending arrays; complete source support for gradient and horizons."""
    known=observed & np.isfinite(z)
    zz=np.where(known,z,np.nan).astype('float32')
    dy,dx=np.gradient(zz,resolution)
    finite=known & np.isfinite(dx)&np.isfinite(dy)
    finite[[0,-1],:]=False;finite[:,[0,-1]]=False
    valid=finite.copy()
    slope=np.rad2deg(np.arctan(np.hypot(dx,dy)))
    aspect=np.arctan2(-dx,-dy)
    norm=np.sqrt(1+dx*dx+dy*dy)
    exposure=np.zeros(z.shape,'float32')
    for az in range(0,360,45):
        ar=np.deg2rad(az)
        horizon=np.full(z.shape,-np.pi/2,'float32')
        for distance in distances:
            dr=int(round(np.cos(ar)*distance/resolution));dc=int(round(np.sin(ar)*distance/resolution))
            shifted=ndi.shift(zz,(-dr,-dc),order=0,mode='constant',cval=np.nan,prefilter=False)
            support=ndi.shift(known.astype('uint8'),(-dr,-dc),order=0,mode='constant',cval=0,prefilter=False).astype(bool)
            valid &= support
            horizon=np.maximum(horizon,np.where(support,np.arctan2(shifted-zz,np.hypot(dr,dc)*resolution),-np.pi/2))
        for el in [15,30,45,60]:
            er=np.deg2rad(el)
            incidence=(-dx*np.sin(ar)*np.cos(er)-dy*np.cos(ar)*np.cos(er)+np.sin(er))/norm
            exposure+=np.where(er>horizon,np.maximum(incidence,0),0)/32
    f=np.stack([zz,slope,np.sin(aspect),np.cos(aspect),exposure]).astype('float32')
    f[:,~np.isfinite(f).all(axis=0)]=0
    return f,valid
