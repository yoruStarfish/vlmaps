"""Calibrated depth -> local hit/free evidence -> native 2D occupancy fusion.

Generation has no reference-map or semantic inputs. The veto runs AFTER the
existing obstacle processing and can only remove proven-free original cells.
"""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation


def read_confidence(path,shape,meta):
    """Decode native posterior and per-frame counts on the occupancy lattice."""
    with Path(path).open('rb') as stream:
        if stream.read(8)!=b'RCONF01\0': raise ValueError('Invalid confidence header')
        rows,cols,x,y,res=struct.unpack('<iifff',stream.read(20))
        if ((rows,cols)!=tuple(shape) or [x,y,res]!=[meta[k] for k in ['x_min','y_min','resolution']]):
            raise ValueError('Confidence and occupancy grids differ')
        raw=stream.read()
    size=rows*cols
    if len(raw)!=size*9: raise ValueError('Invalid confidence payload size')
    probability=np.frombuffer(raw,np.int8,count=size).reshape(shape)
    hits=np.frombuffer(raw,'<u4',count=size,offset=size).reshape(shape)
    free=np.frombuffer(raw,'<u4',count=size,offset=size*5).reshape(shape)
    if not np.all((probability>=-1)&(probability<=100)): raise ValueError('Invalid posterior')
    return {key:np.flipud(value).copy() for key,value in
            [('probability',probability),('hit_frames',hits),('free_frames',free)]}


def input_manifest(data, cfg, options):
    data = Path(data).resolve()
    from vlmaps.utils.pose_snapshot import validate_pose_snapshot, snapshot_image_root
    snapshot=validate_pose_snapshot(data,require=cfg.get('pose_validation',{}).get('require_snapshot',False))
    if cfg['pose_info']['pose_type'] != 'mobile_base' or cfg['pose_info']['rot_type'] != 'quat':
        raise ValueError('Depth occupancy requires mobile-base quaternion poses')
    axes = np.array([cfg['pose_info'][k] for k in ['base_forward_axis', 'base_left_axis', 'base_up_axis']])
    if not np.allclose(axes, np.eye(3)):
        raise ValueError('Depth occupancy currently requires standard ROS base axes')
    paths = sorted((snapshot_image_root(data) / 'depth').glob('*.npy'), key=lambda p: int(p.stem))
    poses = np.loadtxt(data / 'poses.txt', ndmin=2)
    if not paths or poses.shape != (len(paths), 7) or not np.isfinite(poses).all():
        raise ValueError('Require one finite 7-value pose per numeric depth frame')
    if not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, atol=1e-3):
        raise ValueError('Invalid pose quaternions')
    k = np.array(cfg['cam_calib_mat'], float).reshape(3, 3)
    ext = np.eye(4)
    ext[:3, :3] = np.array(cfg['pose_info']['base2cam_rot'], float).reshape(3, 3)
    ext[:3, 3] = cfg['pose_info'].get('base2cam_translation', [.25, 0., cfg['pose_info']['camera_height']])
    if not np.isfinite(k).all() or not np.isfinite(ext).all() or k[0,0] <= 0 or k[1,1] <= 0:
        raise ValueError('Invalid camera calibration')
    if not np.allclose(ext[:3,:3].T @ ext[:3,:3], np.eye(3), atol=1e-5):
        raise ValueError('Invalid camera rotation')
    params = {str(k): str(v) for k,v in options['grid_parameters'].items()}
    if params.get('Grid/Sensor') != '1' or params.get('Grid/3D') != 'false' or params.get('Grid/RayTracing') != 'true':
        raise ValueError('Require depth-only 2D grids with ray tracing')
    if abs(float(params['Grid/CellSize']) - cfg['cell_size']) > 1e-8:
        raise ValueError('Occupancy and VLMap cell sizes must agree')
    if not (.5 < float(params['GridGlobal/ProbHit']) < 1 and 0 < float(params['GridGlobal/ProbMiss']) < .5):
        raise ValueError('Invalid hit/miss probabilities')
    native_source=Path(__file__).resolve().parents[2]/'tools/rtabmap_grid_replay'
    native_hash=hashlib.sha256(b''.join((native_source/name).read_bytes()
        for name in ['depth_grids.cpp','main.cpp'])).hexdigest()
    manifest = dict(version=4, data=str(data), poses_sha256=hashlib.sha256((data/'poses.txt').read_bytes()).hexdigest(),
        pose_graph_sha256=None if snapshot is None else snapshot['graph_sha256'],native_source_sha256=native_hash,
        calibration=dict(K=k.tolist(), camera_to_base=ext.tolist()), grid_size=cfg['grid_size'],
        cell_size=cfg['cell_size'], parameters=params,
        depth_files=[[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in paths],
        sensor_depth_files=[[p.with_suffix('.png').name, p.with_suffix('.png').stat().st_size,
                             p.with_suffix('.png').stat().st_mtime_ns]
                            for p in paths if p.with_suffix('.png').exists()])
    return manifest, paths, poses, k, ext


def build_depth_occupancy(data, cfg, options, output_dir, force=False):
    manifest, paths, poses, k, ext = input_manifest(data, cfg, options)
    output_dir = Path(output_dir).resolve(); output_dir.mkdir(parents=True, exist_ok=True)
    cache = output_dir / 'depth_occupancy.npz'
    if cache.exists() and not force:
        with np.load(cache, allow_pickle=False) as f:
            if json.loads(str(f['manifest'])) == manifest:
                return cache
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo / 'application'))
    from replay_rtabmap_grids import build_helper, read_native
    helper = build_helper(repo / 'tools/rtabmap_grid_replay', output_dir/'build', Path('/opt/ros/humble'))
    rotations = Rotation.from_quat(poses[:,3:]).as_matrix()
    first = np.eye(4); first[:3,:3] = rotations[0]; first[:3,3] = poses[0,:3]
    manifest_path = output_dir/'depth_manifest.bin'
    temporary = []
    shape = None
    def string(stream, value):
        raw = str(value).encode(); stream.write(struct.pack('<I',len(raw))); stream.write(raw)
    try:
        # Float TIFF preserves depth meters, including NaNs, with no millimeter
        # quantization. Temporary files are local outputs, never dataset edits.
        depth_dir = output_dir/'depth_input'; depth_dir.mkdir(exist_ok=True)
        image_paths = []
        for i, path in enumerate(paths):
            d = np.load(path, allow_pickle=False)
            if d.ndim != 2 or d.dtype.kind != 'f' or np.isinf(d).any() or np.any(d[np.isfinite(d)] < 0):
                raise ValueError(f'Expected nonnegative float depth in meters: {path}')
            if shape is None: shape = d.shape
            if shape != d.shape: raise ValueError('Depth resolution changed')
            sensor_path = path.with_suffix('.png')
            if sensor_path.exists():
                sensor = cv2.imread(str(sensor_path),cv2.IMREAD_UNCHANGED)
                if sensor is not None and sensor.dtype==np.uint16 and sensor.shape==shape:
                    valid = np.isfinite(d)&(d>0)
                    if (np.array_equal(valid,sensor>0)
                            and np.allclose(sensor[valid].astype(float)*.001,d[valid],rtol=0,atol=5e-6)):
                        # Retain the sensor's integer depth representation when
                        # it is exactly equivalent to the exported meter depth.
                        image_paths.append(sensor_path.resolve())
                        continue
            image = depth_dir / (path.stem+'.tiff')
            if not cv2.imwrite(str(image), d.astype(np.float32)):
                raise OSError('Cannot serialize depth')
            temporary.append(image); image_paths.append(image)
        with manifest_path.open('wb') as stream:
            stream.write(b'RDEPTH1\0'); stream.write(struct.pack('<I',len(manifest['parameters'])))
            for key,value in sorted(manifest['parameters'].items()): string(stream,key); string(stream,value)
            stream.write(np.array(k,dtype='<f8').tobytes()); stream.write(np.array(ext[:3],dtype='<f4').tobytes())
            stream.write(struct.pack('<iiI',shape[1],shape[0],len(paths)))
            for i,image in enumerate(image_paths):
                pose = np.eye(4); pose[:3,:3] = rotations[i]; pose[:3,3] = poses[i,:3]
                relative = np.linalg.inv(first) @ pose
                # Monotonic synthetic IDs keep fusion ordering independent of
                # filenames; the numeric image IDs are only data associations.
                stream.write(struct.pack('<i',i+1)); stream.write(np.array(relative[:3],dtype='<f4').tobytes())
                string(stream,image)
        payload = output_dir/'raw_depth_local_grids.bin'
        subprocess.run([str(helper.with_name('rtabmap_depth_grids')),str(manifest_path),str(payload)],check=True)
        assembled = output_dir/'depth_assembled.bin'
        subprocess.run([str(helper),str(payload),str(assembled),'batch'],check=True)
        pgm,meta = read_native(assembled)
        confidence=read_confidence(str(assembled)+'.confidence.bin',pgm.shape,meta)
        occupancy = np.where(pgm < 128, 100, np.where(pgm > 240, 0, -1)).astype(np.int8)
        current = input_manifest(data,cfg,options)[0]
        if current != manifest: raise RuntimeError('Depth/pose inputs changed during generation')
        pending = cache.with_suffix('.pending.npz')
        np.savez_compressed(pending, occupancy=occupancy, x_min=meta['x_min'],y_min=meta['y_min'],
                            resolution=meta['resolution'], manifest=json.dumps(manifest),
                            **confidence,
                            native_metadata=(output_dir/'depth_assembled.bin.json').read_text())
        pending.replace(cache)
        cv2.imwrite(str(output_dir/'depth_occupancy.png'),pgm)
        return cache
    finally:
        for path in temporary: path.unlink(missing_ok=True)


def _boundary_connected_free(mask,eligible):
    """Select free evidence connected to an existing silhouette, not new holes."""
    edge=mask & ~cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8),
                           borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
    count,labels=cv2.connectedComponents((mask&eligible).astype(np.uint8))
    allowed=np.zeros(count,bool)
    allowed[np.unique(labels[edge&eligible])]=True
    allowed[0]=False
    return allowed[labels]


def _retain_observed_shapes(before,after,observed,minimum):
    """Undo carving of a parent if it would isolate a tiny observed object."""
    if minimum<=0: return after
    result=after.copy()
    _,parents,parent_stats,_=cv2.connectedComponentsWithStats(before.astype(np.uint8))
    count,children,stats,_=cv2.connectedComponentsWithStats(after.astype(np.uint8))
    for child in range(1,count):
        if stats[child,cv2.CC_STAT_AREA]>=minimum: continue
        fragment=children==child
        if not np.any(fragment&observed): continue
        y,x=np.argwhere(fragment)[0]
        parent=parents[y,x]
        if parent_stats[parent,cv2.CC_STAT_AREA]>=minimum:
            result[parents==parent]=True
    return result


def veto_obstacles(original, occupancy, meta, cfg, crop_origin, options,confidence=None):
    """Conservative removal after existing smoothing; unknown never clears."""
    original = np.asarray(original, bool)
    r,c = np.indices(original.shape)
    # Use the interior center of each VLMap cell. int()/trunc() produces cells
    # toward zero, so positive/negative halves have opposite half-cell offsets.
    qx = cfg['grid_size']/2-r-crop_origin[0]
    qy = cfg['grid_size']/2-c-crop_origin[1]
    x = (qx+np.sign(qx)*.5)*cfg['cell_size']
    y = (qy+np.sign(qy)*.5)*cfg['cell_size']
    col = np.floor((x-meta['x_min'])/meta['resolution']).astype(int)
    row = occupancy.shape[0]-1-np.floor((y-meta['y_min'])/meta['resolution']).astype(int)
    inside = (row>=0)&(row<occupancy.shape[0])&(col>=0)&(col<occupancy.shape[1])
    can_clear = np.zeros(original.shape,bool)
    # Stay away from BOTH obstacles and unknown boundaries. Distance to a known
    # obstacle alone could falsely clear an unobserved gap near the map edge.
    distance = distance_transform_edt(np.pad(occupancy==0,1,constant_values=False))[1:-1,1:-1]*meta['resolution']
    can_clear[inside] = ((occupancy[row[inside],col[inside]]==0)
        & (distance[row[inside],col[inside]] > options['obstacle_margin_m']+1e-6))
    protected=np.zeros(original.shape,bool)
    observed=np.zeros(original.shape,bool)
    observed[inside]=occupancy[row[inside],col[inside]]==100
    if np.any(occupancy==100):
        occupied_distance=distance_transform_edt(occupancy!=100)*meta['resolution']
        protected[inside]=occupied_distance[row[inside],col[inside]]<=options['obstacle_margin_m']+1e-6
    # The obstacle margin protects edges during carving. Actual occupied cells
    # decide which small fragments are real objects; a nearby margin alone is
    # not enough to preserve an isolated free-space speckle.
    from vlmaps.utils.geometry_evidence import stabilize_deletions
    result = stabilize_deletions(original,can_clear,options['min_fragment_cells'],
        clear_patch_min_cells=options['min_clear_patch_cells'],
        clear_patch_opening=options['opening_radius_cells'],gaussian_sigma=cfg['gaussian_sigma'],
        fragment_policy=options.get('fragment_policy','remove'),protected=protected,observed=observed)
    refinement=options.get('boundary_refinement',{})
    if refinement.get('enabled',False):
        if confidence is None: raise ValueError('Boundary refinement requires rebuilt depth confidence evidence')
        minimum=refinement['min_free_frames'];maximum=refinement['max_occupancy_probability']
        tolerance=refinement['registration_tolerance_cells']
        if (not isinstance(minimum,int) or minimum<1 or not 0<maximum<.5
                or not isinstance(tolerance,int) or tolerance<1):
            raise ValueError('Invalid confidence/registration requirements')
        for key in ['probability','hit_frames','free_frames']:
            if np.asarray(confidence[key]).shape!=occupancy.shape: raise ValueError('Confidence lattice mismatch')
        # Strong, repeated free-space observations may remove a narrow stale
        # edge inside the ordinary margin. Keep one full cell around occupied
        # geometry for raster/registration uncertainty and preserve unknown edges.
        near_occupied=cv2.dilate((occupancy==100).astype(np.uint8),
            np.ones((3,3),np.uint8),iterations=tolerance).astype(bool)
        unknown_distance=distance_transform_edt(np.pad(occupancy!=-1,1,constant_values=False))[1:-1,1:-1]*meta['resolution']
        strong=((occupancy==0)&(confidence['probability']>=0)
            &(confidence['probability']<maximum*100)&(confidence['free_frames']>=minimum)
            &~near_occupied&(unknown_distance>options['obstacle_margin_m']+1e-6))
        clear_edge=np.zeros(original.shape,bool)
        clear_edge[inside]=strong[row[inside],col[inside]]
        # Carve inward from an existing silhouette, through strongly observed
        # free cells only. Isolated interior evidence cannot punch a new hole.
        # This also handles a stale edge wider than the ordinary margin.
        boundary=_boundary_connected_free(result,clear_edge)
        before_boundary=result
        result=stabilize_deletions(result,boundary,options['min_fragment_cells'],
            fragment_policy=options.get('fragment_policy','remove'),observed=observed)
        # Retain the previous outline if carving isolates an observed part;
        # never grow a quota-sized patch or invent a connecting bridge.
        result=_retain_observed_shapes(before_boundary,result,observed,options['min_fragment_cells'])
        can_clear|=boundary
    if np.any(result & ~original): raise AssertionError('Geometry veto added an obstacle')
    return result, can_clear


def apply_cached_veto(free_mask, cache, cfg, options, crop_origin, data):
    expected = input_manifest(data,cfg,options)[0]
    with np.load(cache,allow_pickle=False) as f:
        if json.loads(str(f['manifest'])) != expected:
            raise ValueError('Depth occupancy cache is stale; rebuild it for these depths, poses and calibration')
        meta = {k:float(f[k]) for k in ['x_min','y_min','resolution']}
        confidence={k:f[k] for k in ['probability','hit_frames','free_frames']} if 'probability' in f else None
        result,_ = veto_obstacles(~np.asarray(free_mask,bool),f['occupancy'],meta,cfg,crop_origin,options['veto'],confidence)
    return ~result
