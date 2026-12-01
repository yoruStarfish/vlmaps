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
    args=parser.parse_args()
    if args.output_data is None:
        args.output_data=args.session/'results'
    if args.data is not None and args.database is None:
        parser.error('舊流程使用 --data 時，請一併指定 --database')
    return args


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
        export_session(args.session,args.database)
        args.data=args.session.resolve()
        args.database=args.data/'rtabmap.db'
    print(f'RTAB-Map 資料庫：{args.database.resolve()}',flush=True)
    print(f'建圖輸出資料夾： {args.output_data.resolve()}',flush=True)
    print(f'建圖與相機設定： {args.config.resolve()}',flush=True)
    print('[1/3] 檢查影像 ID 並匯出最終優化姿態',flush=True)
    output=args.output_data.resolve()
    info=prepare_optimized_dataset(args.data,args.database,output,link_images=not session_mode)
    if 'source_pose_difference' in info:
        print('Final graph pose differences: '+json.dumps(info['source_pose_difference']),flush=True)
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
    print('[2/3] 建立或載入 VLMap 語意特徵',flush=True)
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
    print('[3/3] 產生障礙物地圖',flush=True)
    model.generate_obstacle_map(h_min=.35,h_max=1.5)
    if model.uses_geometry_obstacles():
        model.customize_obstacle_map(cfg.potential_obstacle_names,cfg.obstacle_names)
        validate_pose_snapshot(output,require=True)
        model.save_geometry_obstacle_map(output)
        print('Saved depth geometry and retained semantic H5: '+str(output/'obstacle_map.png'),flush=True)
        return
    geometry_settings=cfg.get('depth_occupancy')
    geometry_enabled=bool(geometry_settings and geometry_settings.get('enabled',False))
    if geometry_settings is not None: geometry_settings.enabled=False
    model.customize_obstacle_map(cfg.potential_obstacle_names,cfg.obstacle_names)
    cv2.imwrite(str(output/'obstacle_map_pose_only.png'),model.obstacles_new_cropped.astype(np.uint8)*255)
    if geometry_settings is not None: geometry_settings.enabled=geometry_enabled
    model.obstacles_new_cropped=model.apply_depth_occupancy(model.obstacles_new_cropped)
    destination=output/'obstacle_map.png'
    cv2.imwrite(str(destination),model.obstacles_new_cropped.astype(np.uint8)*255)
    (output/'obstacle_crop.json').write_text(json.dumps(dict(rmin=int(model.rmin),cmin=int(model.cmin),
        rmax=int(model.rmax),cmax=int(model.cmax),cell_size=float(model.cs),grid_size=int(model.gs))))
    print('Saved consistent semantic obstacle map: '+str(destination),flush=True)


if __name__=='__main__':main()
