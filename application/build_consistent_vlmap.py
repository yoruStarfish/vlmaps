"""指定一個收集資料夾，自動匯出 keyframe、最終姿態並建立 VLMap。"""
import argparse
import json
import os
from pathlib import Path
import sys

# ===== 日常建圖設定：更換資料時，集中修改這裡 =====
WORKSPACE = Path(__file__).resolve().parents[2]

# 日常只改這一行。資料夾內放本次 rtabmap.db，其餘自動產生：
# rgb/、depth/、results/。不必手動篩 keyframe 或匯出 poses.txt。
SESSION_DIR = WORKSPACE / 'dataset_visual_slam/20261201_110157'

# 相機標定、建圖解析度、障礙物與語意設定。
MAP_CONFIG = WORKSPACE / 'vlmapsSrc/config/map_config/vlmap_tracer_visual.yaml'
RANDOM_SEED = 0

# 相機深度倍率：匯出時每個深度值乘上它。20261204 以同時刻光達比對，RealSense 深度短約 4.6%（1.046）。
# 1.0 為不修正；同一收集資料夾只能用一種倍率，改值要用新資料夾。
DEPTH_SCALE = 1.0

# 第 4 步用偵測模型找的小物件（英文名稱）；過濾門檻在 MAP_CONFIG 的 object_layer。
# 新增類別後，要用中文指令呼叫時，llm_brain.py / llm_brain_ch.py 的物件清單也要加。
OBJECT_CLASSES = ['microwave', 'fire extinguisher', 'bucket', 'rice cooker', 'bowl',
                  'kettle', 'bottle', 'plant', 'sandwich', 'telephone']
# ==============================================


def parse_args():
    parser=argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--session',type=Path,default=SESSION_DIR,
                        help='本次收集資料夾，內含 rtabmap.db')
    parser.add_argument('--data',type=Path,default=None,
                        help='相容舊流程：使用已整理的 RGB-D，跳過自動匯出')
    parser.add_argument('--database',type=Path,default=None,
                        help='首次匯入既有 .db；平常直接讀取收集資料夾內的 rtabmap.db')
    parser.add_argument('--output-data',type=Path,default=None,
                        help='結果資料夾；預設是收集資料夾內的 results/')
    parser.add_argument('--prepare-only',action='store_true',help='只整理 keyframe 與姿態，不執行模型建圖')
    parser.add_argument('--config',type=Path,default=MAP_CONFIG,help='建圖與相機標定 YAML')
    parser.add_argument('--seed',type=int,default=RANDOM_SEED,help='特徵建圖隨機種子')
    parser.add_argument('--depth-scale',type=float,default=DEPTH_SCALE,help='匯出深度乘上的倍率（相機深度校正）')
    args=parser.parse_args()
    if args.output_data is None:
        args.output_data=args.session/'results'
    if args.data is not None and args.database is None:
        parser.error('舊流程使用 --data 時，請一併指定 --database')
    if args.data is not None and args.depth_scale!=1.0:
        parser.error('--depth-scale 只在匯出時套用，不能用於 --data 舊流程')
    return args


def write_nav_map(output,crop,scale=1.0,name='nav_map.yaml'):
    """Nav2 地圖 YAML，座標與導航查詢 TracerLangRobot._grid_to_world 一致。

    scale>1 表示地圖比實際大，整張以起點為中心縮小；導航時 VLMAP_MAP_SCALE 要設同一個值。
    """
    half=crop['grid_size']/2; cs=crop['cell_size']/scale
    # Nav2 origin 是左下角像素的外緣；格點座標落在像素中心。
    x=(crop['cmin']-half-.5)*cs; y=(half-crop['rmax']-.5)*cs
    (output/name).write_text(
        f'image: obstacle_map.png\nresolution: {cs}\norigin: [{x:.4f}, {y:.4f}, 0.0]\n'
        'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.19\nmode: trinary\n')


def write_lidar_nav_map(output,database,name='nav_map_lidar'):
    """光達輔助建圖時，另存 RTAB-Map 的光達占用圖（比對／備用），座標與 nav_map.yaml 相同。

    資料庫不是光達畫的網格（Grid/Sensor 不是 0）就跳過，回傳 None。
    導航座標 = 第一個 keyframe 的 base 座標轉 90°：x_nav=-y、y_nav=x
    （與 VLMap 格子及 TracerLangRobot._grid_to_world 一致）。
    """
    import sqlite3,subprocess
    import cv2
    import numpy as np
    from scipy.spatial.transform import Rotation
    from vlmaps.utils.rtabmap_grid_io import grid_parameters,optimized_poses,write_payload
    from replay_rtabmap_grids import build_helper,read_native
    connection=sqlite3.connect(Path(database).resolve().as_uri()+'?mode=ro',uri=True)
    try:
        params=grid_parameters(connection)
        if params.get('Grid/Sensor')!='0':
            print(f'資料庫網格不是光達（Grid/Sensor={params.get("Grid/Sensor")}），不產生 {name}.yaml',flush=True)
            return None
        work=output/'lidar_grid'; work.mkdir(exist_ok=True)
        # 用最終優化姿態重組各節點的光達局部網格，與 VLMap 用的姿態完全相同。
        write_payload(connection,optimized_poses(connection),params,work/'local_grids.bin')
    finally:
        connection.close()
    helper=build_helper(WORKSPACE/'vlmapsSrc/tools/rtabmap_grid_replay',WORKSPACE/'temp/rtabmap_grid_replay/build',
                        Path('/opt/ros')/os.environ.get('ROS_DISTRO','humble'))
    subprocess.run([str(helper),str(work/'local_grids.bin'),str(work/'assembled.bin'),'batch'],check=True)
    native,meta=read_native(work/'assembled.bin')
    res,H=meta['resolution'],native.shape[0]
    # 錨點：VLMap 以 poses.txt 第一列為原點。
    first=np.loadtxt(output/'poses.txt',ndmin=2)[0]
    anchor=np.eye(4); anchor[:3,:3]=Rotation.from_quat(first[3:7]).as_matrix(); anchor[:3,3]=first[:3]
    def map_to_nav(x,y):
        b=np.linalg.inv(anchor)@np.vstack([x,y,np.zeros_like(x),np.ones_like(x)])
        return -b[1],b[0]
    rows,cols=np.nonzero(native!=205)
    nx,ny=map_to_nav(meta['x_min']+(cols+.5)*res,meta['y_min']+(H-1-rows+.5)*res)
    x0,y0=nx.min()-res,ny.min()-res
    W_out,H_out=int(np.ceil((nx.max()+res-x0)/res)),int(np.ceil((ny.max()+res-y0)/res))
    # 每個輸出格子中心反推回原圖取值（最近鄰）。
    rr,cc=np.indices((H_out,W_out))
    xn=x0+(cc+.5)*res; yn=y0+(H_out-1-rr+.5)*res
    m=anchor@np.vstack([yn.ravel(),-xn.ravel(),np.zeros(xn.size),np.ones(xn.size)])
    u=np.floor((m[0]-meta['x_min'])/res).astype(int); v=H-1-np.floor((m[1]-meta['y_min'])/res).astype(int)
    inside=(u>=0)&(u<native.shape[1])&(v>=0)&(v<H)
    image=np.full(H_out*W_out,205,np.uint8); image[inside]=native[v[inside],u[inside]]
    image=image.reshape(H_out,W_out)
    # 起始朝向不是 90° 整數倍時，最近鄰可能漏掉細牆；把每個障礙格再直接投影一次。
    occ=native[rows,cols]==0
    oc=((nx[occ]-x0)/res).astype(int); orow=H_out-1-((ny[occ]-y0)/res).astype(int)
    image[orow,oc]=0
    if not cv2.imwrite(str(output/f'{name}.pgm'),image): raise OSError(f'無法寫入 {name}.pgm')
    (output/f'{name}.yaml').write_text(
        f'image: {name}.pgm\nresolution: {res}\norigin: [{x0:.4f}, {y0:.4f}, 0.0]\n'
        'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\nmode: trinary\n')
    print(f'光達 Nav2 地圖：{output/(name+".yaml")}',flush=True)
    return output/f'{name}.yaml'


def main():
    args=parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from vlmaps.utils.pose_snapshot import (
        prepare_optimized_dataset, validate_pose_snapshot, stamp_map_snapshot,
    )

    session_mode=args.data is None
    if session_mode:
        from vlmaps.utils.mapping_session import export_session
        print(f'本次收集資料夾： {args.session.resolve()}',flush=True)
        export_session(args.session,args.database,args.depth_scale)
        args.data=args.session.resolve()
        args.database=args.data/'rtabmap.db'
    print(f'RTAB-Map 資料庫：{args.database.resolve()}',flush=True)
    print(f'建圖輸出資料夾： {args.output_data.resolve()}',flush=True)
    print(f'建圖與相機設定： {args.config.resolve()}',flush=True)
    print('[1/4] 檢查影像 ID 並匯出最終優化姿態',flush=True)
    output=args.output_data.resolve()
    info=prepare_optimized_dataset(args.data,args.database,output,link_images=not session_mode)
    if 'source_pose_difference' in info:
        print('Final graph pose differences: '+json.dumps(info['source_pose_difference']),flush=True)
    # 光達輔助建圖的資料庫：另存光達網格供比對／備用（導航預設仍用視覺的 nav_map.yaml）。
    write_lidar_nav_map(output,args.database)
    if args.prepare_only:
        print(f'已整理 {len(info["node_ids"])} 個 keyframe；建圖結果將放在 {output}',flush=True)
        return
    import cv2
    import numpy as np
    from omegaconf import OmegaConf
    cfg=OmegaConf.load(args.config)
    cfg.pose_validation={'require_snapshot':True}
    # Legacy debug exports use the working directory; keep every artifact in
    # this new dataset so no original debug/map files are overwritten.
    os.chdir(output)
    # Import the standard class: its geometry/customization is the same as
    # VLMapTracer, and it does not globally monkey-patch numpy.load().
    from vlmaps.map.vlmap import VLMap
    np.random.seed(args.seed)
    model=VLMap(cfg,str(output))
    h5=output/'vlmap/vlmaps.h5df'
    completed=output/'semantic_build_complete.json'
    print('[2/4] 建立或載入 VLMap 語意特徵',flush=True)
    if completed.exists() and h5.exists():
        previous=json.loads(completed.read_text())
        if previous['graph_sha256']!=info['graph_sha256']:
            raise ValueError('Saved semantic map belongs to a different pose graph')
    else:
        # An interrupted feature build cannot be resumed safely by the legacy
        # builder, which does not skip mapped frames. Never silently mix it.
        if h5.exists(): raise ValueError('Incomplete existing H5; use a fresh output folder')
        model.create_map(output)
        validate_pose_snapshot(output,require=True)
        stamp_map_snapshot(output,h5,cfg=cfg)
        completed.write_text(json.dumps(dict(graph_sha256=info['graph_sha256'],seed=args.seed)))
    model.load_map(str(output))
    print('[3/4] 產生障礙物地圖',flush=True)
    model.generate_obstacle_map(h_min=.35,h_max=1.5)
    if model.uses_geometry_obstacles():
        model.customize_obstacle_map(cfg.potential_obstacle_names,cfg.obstacle_names)
        validate_pose_snapshot(output,require=True)
        model.save_geometry_obstacle_map(output)
        print('Saved depth geometry and retained semantic H5: '+str(output/'obstacle_map.png'),flush=True)
        return
    model.customize_obstacle_map(cfg.potential_obstacle_names,cfg.obstacle_names)
    destination=output/'obstacle_map.png'
    cv2.imwrite(str(destination),model.obstacles_new_cropped.astype(np.uint8)*255)
    crop=dict(rmin=int(model.rmin),cmin=int(model.cmin),
        rmax=int(model.rmax),cmax=int(model.cmax),cell_size=float(model.cs),grid_size=int(model.gs))
    (output/'obstacle_crop.json').write_text(json.dumps(crop))
    write_nav_map(output,crop)
    print('Saved consistent semantic obstacle map: '+str(destination),flush=True)
    print('[4/4] 建立物件層與 Nav2 地圖',flush=True)
    from vlmaps.map.object_layer import build_object_layer
    layer=build_object_layer(output,cfg,OBJECT_CLASSES)
    print(f'物件層：{layer}\nNav2 地圖：{output/"nav_map.yaml"}',flush=True)


if __name__=='__main__':main()
