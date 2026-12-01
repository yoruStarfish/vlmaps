"""Bind exported RGB-D poses to one saved, final RTAB-Map graph snapshot."""
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
from scipy.spatial.transform import Rotation
from vlmaps.utils.rtabmap_grid_io import optimized_poses


def snapshot_image_root(data):
    """Session results reference the one RGB-D copy in their collection folder."""
    data=Path(data)
    metadata=data/'poses_source.json'
    if metadata.exists():
        info=json.loads(metadata.read_text())
        if info.get('images_in_source',False):
            return Path(info['source_data'])
    return data


def image_manifest(data):
    data=snapshot_image_root(data)
    return [[kind,p.name,p.stat().st_size,p.stat().st_mtime_ns]
            for kind,suffix in [('rgb','png'),('depth','npy')]
            for p in sorted((Path(data)/kind).glob('*.'+suffix),key=lambda p:int(p.stem))]


def graph_snapshot(database):
    database=Path(database).resolve()
    with sqlite3.connect(database.as_uri()+'?mode=ro',uri=True) as connection:
        connection.execute('BEGIN')
        poses=optimized_poses(connection)
    digest=hashlib.sha256()
    for node,pose in sorted(poses.items()):
        digest.update(np.array([node],dtype='<i4').tobytes())
        digest.update(np.array(pose,dtype='<f4').tobytes())
    return poses,digest.hexdigest()


def validate_pose_snapshot(data, require=False, check_database=True):
    data=Path(data).resolve(); metadata=data/'poses_source.json'
    if not metadata.exists():
        if require:
            raise ValueError('Missing poses_source.json: prepare the dataset from the final optimized graph first')
        return None
    info=json.loads(metadata.read_text())
    if hashlib.sha256((data/'poses.txt').read_bytes()).hexdigest()!=info['poses_sha256']:
        raise ValueError('poses.txt changed after export; rebuild a consistent optimized dataset')
    images=snapshot_image_root(data)
    depth_ids=sorted(int(p.stem) for p in (images/'depth').glob('*.npy'))
    rgb_ids=sorted(int(p.stem) for p in (images/'rgb').glob('*.png'))
    if depth_ids!=info['node_ids'] or rgb_ids!=info['node_ids']:
        raise ValueError('Image IDs differ from the pose snapshot; do not mix frame sequences')
    if 'image_files' in info and image_manifest(data)!=info['image_files']:
        raise ValueError('RGB/depth files changed after export; create a new consistent dataset')
    if check_database:
        _,digest=graph_snapshot(info['database'])
        if digest!=info['graph_sha256']:
            raise ValueError('The optimized graph changed after export; re-export into a new output dataset before rebuilding')
    return info


def prepare_optimized_dataset(source, database, output, link_images=True):
    source,output=Path(source).resolve(),Path(output).resolve()
    if source==output: raise ValueError('Use a new output directory; original data must be preserved')
    ids=sorted(int(p.stem) for p in (source/'depth').glob('*.npy'))
    if not ids or ids!=sorted(int(p.stem) for p in (source/'rgb').glob('*.png')):
        raise ValueError('Require matching numeric RGB/depth files')
    poses,digest=graph_snapshot(database)
    if ids!=sorted(poses): raise ValueError('Exported image IDs differ from the final optimized graph')
    output.mkdir(parents=True,exist_ok=True)
    metadata=output/'poses_source.json'
    if metadata.exists():
        info=validate_pose_snapshot(output,require=True)
        if info['graph_sha256']!=digest or info['source_data']!=str(source):
            raise ValueError('Output belongs to another snapshot; choose a fresh output directory')
        return info
    if any(output.iterdir()): raise ValueError('Refusing to mix a new pose snapshot into an existing output directory')
    matrices=np.array([poses[node] for node in ids])
    exported=np.column_stack((matrices[:,:,3],Rotation.from_matrix(matrices[:,:,:3]).as_quat()))
    # Preserve enough digits to reconstruct float32 optimized transforms.
    np.savetxt(output/'poses.txt',exported,fmt='%.12g')
    if link_images:
        (output/'rgb').symlink_to(source/'rgb',target_is_directory=True)
        (output/'depth').symlink_to(source/'depth',target_is_directory=True)
    info=dict(version=1,database=str(Path(database).resolve()),source_data=str(source),
              graph_sha256=digest,node_ids=ids,image_files=image_manifest(source),
              poses_sha256=hashlib.sha256((output/'poses.txt').read_bytes()).hexdigest())
    if not link_images:
        info['images_in_source']=True
    # Input poses are optional and only used for a historical comparison.
    # The actual build always uses the optimized graph from the database.
    original=(np.loadtxt(source/'poses.txt',ndmin=2)
              if (source/'poses.txt').exists() else None)
    if original is not None and original.shape==exported.shape:
        shift=np.linalg.norm(original[:,:3]-exported[:,:3],axis=1)
        angle=(Rotation.from_quat(original[:,3:]).inv()*Rotation.from_quat(exported[:,3:])).magnitude()*180/np.pi
        info['source_pose_difference']=dict(max_translation_m=float(shift.max()),
            median_translation_m=float(np.median(shift)),frames_over_25cm=int((shift>.25).sum()),
            max_rotation_deg=float(angle.max()))
    metadata.write_text(json.dumps(info,indent=2))
    validate_pose_snapshot(output,require=True)
    return info


def geometry_config_hash(cfg):
    from omegaconf import OmegaConf
    if OmegaConf.is_config(cfg): cfg=OmegaConf.to_container(cfg,resolve=True)
    relevant={k:cfg.get(k) for k in ['pose_info','cam_calib_mat','grid_size','cell_size',
                                   'depth_sample_rate','min_depth','max_depth']}
    return hashlib.sha256(json.dumps(relevant,sort_keys=True).encode()).hexdigest()


def stamp_map_snapshot(data,map_path,cfg=None):
    info=validate_pose_snapshot(data)
    if info is None: return
    import h5py
    with h5py.File(map_path,'a') as f:
        f.attrs['poses_sha256']=info['poses_sha256']
        f.attrs['graph_sha256']=info['graph_sha256']
        if cfg is not None: f.attrs['geometry_config_sha256']=geometry_config_hash(cfg)


def validate_map_snapshot(data,map_path,require=False,cfg=None):
    info=validate_pose_snapshot(data,require=require)
    if info is None: return
    import h5py
    with h5py.File(map_path,'r') as f:
        if (f.attrs.get('poses_sha256')!=info['poses_sha256']
                or f.attrs.get('graph_sha256')!=info['graph_sha256']):
            raise ValueError('The semantic H5 was built from different or unverified poses; rebuild it in a fresh dataset')
        if cfg is not None and f.attrs.get('geometry_config_sha256')!=geometry_config_hash(cfg):
            raise ValueError('H5 calibration or geometry settings changed; rebuild into a fresh dataset')
