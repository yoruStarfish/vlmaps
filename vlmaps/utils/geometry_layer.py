"""Geometry owns occupancy; semantic voxels keep their original coordinate grid.

The native map is exported unchanged for ROS. The VLMap adapter conservatively
projects cell footprints: occupied wins, free requires every overlapping cell
to be known free, and missing/partly unknown coverage stays unknown.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import yaml


def load_geometry(cache, data, cfg, options):
    from vlmaps.utils.depth_occupancy import input_manifest
    expected=input_manifest(data,cfg,options)[0]
    with np.load(cache,allow_pickle=False) as f:
        if json.loads(str(f['manifest']))!=expected:
            raise ValueError('Geometry cache does not match these depths, poses and calibration')
        occupancy=f['occupancy'].copy()
        meta={k:float(f[k]) for k in ['x_min','y_min','resolution']}
    _validate(occupancy,meta)
    return occupancy,meta


def _validate(occupancy,meta):
    if occupancy.ndim!=2 or not occupancy.size or not np.isin(occupancy,[-1,0,100]).all():
        raise ValueError('Expected a nonempty unknown/free/occupied geometry grid')
    if not all(np.isfinite(meta[k]) for k in ['x_min','y_min','resolution']) or meta['resolution']<=0:
        raise ValueError('Invalid geometry origin or resolution')


def occupancy_image(states):
    """ROS trinary image values: occupied=0, free=254, unknown=205."""
    if not np.isin(states,[-1,0,100]).all(): raise ValueError('Invalid occupancy states')
    return np.where(states==100,0,np.where(states==0,254,205)).astype(np.uint8)


def project_geometry(occupancy,meta,grid_size,cell_size):
    """Return full VLMap states and a crop covering the native map footprint.

    VLMap uses row=gs/2-trunc(x/cs), col=gs/2-trunc(y/cs). In particular the
    zero bin spans (-cs,cs). Rectangle overlap handles that bin and fractional
    lattice origins without dropping a thin obstacle during resampling.
    """
    _validate(occupancy,meta)
    if not isinstance(grid_size,int) or grid_size<=0 or grid_size%2 or not np.isfinite(cell_size) or cell_size<=0:
        raise ValueError('Require a positive even VLMap grid size and positive cell size')
    gs=grid_size;res=meta['resolution'];height,width=occupancy.shape
    q=gs//2-np.arange(gs)
    lo=np.where(q>0,q,np.where(q<0,q-1,-1))*cell_size
    hi=np.where(q>0,q+1,np.where(q<0,q,1))*cell_size
    known=np.argwhere(occupancy!=-1)
    if len(known):
        xlo=meta['x_min']+known[:,1].min()*res
        xhi=meta['x_min']+(known[:,1].max()+1)*res
        ylo=meta['y_min']+(height-1-known[:,0].max())*res
        yhi=meta['y_min']+(height-known[:,0].min())*res
        if min(xlo,ylo)<lo.min()-res*1e-5 or max(xhi,yhi)>hi.max()+res*1e-5:
            raise ValueError('Observed geometry exceeds grid_size; use a larger grid and rebuild semantic H5')
    # A tiny tolerance avoids a phantom overlap at mathematically equal cell
    # boundaries; it is far below a sensor or grid uncertainty margin.
    eps=1e-5
    x0=np.floor((lo-meta['x_min'])/res+eps).astype(np.int64)
    x1=np.ceil((hi-meta['x_min'])/res-eps).astype(np.int64)
    y0=np.floor((lo-meta['y_min'])/res+eps).astype(np.int64)
    y1=np.ceil((hi-meta['y_min'])/res-eps).astype(np.int64)
    intersect_x=(x1>0)&(x0<width);intersect_y=(y1>0)&(y0<height)
    rows=np.flatnonzero(intersect_x);cols=np.flatnonzero(intersect_y)
    if not len(rows) or not len(cols): raise ValueError('Geometry and VLMap grids do not overlap')
    crop=(int(rows[0]),int(rows[-1]),int(cols[0]),int(cols[-1]))
    xx0=np.clip(x0,0,width)[:,None];xx1=np.clip(x1,0,width)[:,None]
    yy0=np.clip(y0,0,height)[None,:];yy1=np.clip(y1,0,height)[None,:]
    def count(mask):
        integral=cv2.integral(np.flipud(mask).astype(np.uint8),sdepth=cv2.CV_32S)
        return integral[yy1,xx1]-integral[yy0,xx1]-integral[yy1,xx0]+integral[yy0,xx0]
    total=(x1-x0)[:,None]*(y1-y0)[None,:]
    occupied=count(occupancy==100)
    free=count(occupancy==0)
    states=np.full((gs,gs),-1,np.int8)
    states[(total>0)&(free==total)]=0
    states[occupied>0]=100
    return states,crop


def write_geometry_outputs(output,native,meta,aligned,crop,anchor_pose):
    """Keep ROS in the untouched native lattice and label the VLMap adapter."""
    _validate(native,meta)
    _validate(aligned,meta)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    images={'obstacle_map.png':occupancy_image(aligned),
            'obstacle_map_native.pgm':occupancy_image(native)}
    for name,image in images.items():
        if not cv2.imwrite(str(output/name),image): raise OSError('Could not write '+name)
    np.save(output/'obstacle_map_states.npy',aligned,allow_pickle=False)
    descriptor=dict(image='obstacle_map_native.pgm',resolution=meta['resolution'],
        origin=[meta['x_min'],meta['y_min'],0.],negate=0,occupied_thresh=.5,free_thresh=.196)
    (output/'obstacle_map.yaml').write_text(yaml.safe_dump(descriptor,sort_keys=False))
    info=dict(crop,source='raw_depth_geometry',coordinate_frame='initial_base',
        anchor_pose_in_recorded_frame=np.asarray(anchor_pose,dtype=float).tolist(),
        image='obstacle_map.png',row_axis='negative_x',column_axis='negative_y',
        sampling='conservative_cell_footprint_overlap',state_values=dict(unknown=-1,free=0,occupied=100),
        image_values=dict(unknown=205,free=254,occupied=0),
        unknown_is_traversable=False,native_ros_yaml='obstacle_map.yaml',native_ros_image='obstacle_map_native.pgm')
    (output/'obstacle_crop.json').write_text(json.dumps(info,indent=2))
    return info
