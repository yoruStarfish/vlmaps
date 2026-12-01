"""Read-only RGB -> LSeg -> calibrated voxel projection -> H5 diagnosis.

--frames selects diagnostic examples, never rules for map generation. Optional
--rois JSON contains image-space rectangles for checking expected positions.
All valid depth pixels are probed; this is not a replay of random subsampling.
"""
import argparse
import json
from pathlib import Path
import sqlite3
import sys

import cv2
import numpy as np
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=REPO.parent/'dataset_optimized')
    parser.add_argument('--config',type=Path,default=REPO/'config/map_config/vlmap_tracer_visual.yaml')
    parser.add_argument('--frames',nargs='+',type=int,required=True)
    parser.add_argument('--rois',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    # Reuse the existing checkpoint/startup compatibility, without create_map.
    from vlmaps.map.vlmap_tracer import VLMapTracer
    from vlmaps.map.vlmap_builder import VLMapBuilder
    from vlmaps.map.generate_segmentation_map import categories,palette_for
    from vlmaps.utils.clip_utils import get_text_feats_multiple_templates
    from vlmaps.utils.lseg_utils import get_lseg_feat
    from vlmaps.utils.pose_snapshot import validate_map_snapshot
    cfg=OmegaConf.load(args.config);data=args.data.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    rois={} if args.rois is None else json.loads(args.rois.read_text())
    m=VLMapTracer(cfg,str(data));m.load_map(str(data))
    validate_map_snapshot(data,m.map_save_path,require=True,cfg=cfg)
    names=[n for n in categories if n!='other']+['other'];palette=palette_for(names)
    m._init_clip();text=get_text_feats_multiple_templates(names,m.clip_model,512)
    h5_winner=(m.grid_feat@text.T).argmax(axis=1)
    poses=np.loadtxt(data/'poses.txt');paths=sorted((data/'rgb').glob('*.png'),key=lambda p:int(p.stem))
    indices={int(p.stem):i for i,p in enumerate(paths)}
    if len(paths)!=len(poses):raise ValueError('Frame/pose count mismatch')
    k=np.array(cfg.cam_calib_mat).reshape(3,3);kinv=np.linalg.inv(k)
    ext=m.base2cam_tf
    rotations=Rotation.from_quat(poses[:,3:]).as_matrix()
    first=np.eye(4);first[:3,:3]=rotations[0];first[:3,3]=poses[0,:3]
    builder=VLMapBuilder.__new__(VLMapBuilder)
    lseg,transform,crop,base,mean,std=builder._init_lseg()
    info=json.loads((data/'poses_source.json').read_text())
    connection=sqlite3.connect(Path(info['database']).as_uri()+'?mode=ro',uri=True)
    reports=[];roi_panels=[]
    for frame in args.frames:
        index=indices[frame];path=paths[index];rgb=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
        depth=np.load(data/'depth'/(path.stem+'.npy'),allow_pickle=False)
        features=get_lseg_feat(lseg,rgb,['example'],transform,builder.device,crop,base,mean,std)[0]
        fh,fw=features.shape[1:];h,w=depth.shape
        pixel_winner=(features.transpose(1,2,0).reshape(-1,512)@text.T).argmax(axis=1).reshape(fh,fw)
        # Match builder's project_point(scaled_K, depth2pc(pixel + 0.5)).
        yy,xx=np.indices(depth.shape)
        fx=np.maximum(0,np.trunc((xx+.5)*fw/w-.5).astype(int))
        fy=np.maximum(0,np.trunc((yy+.5)*fh/h-.5).astype(int))
        source_labels=pixel_winner[fy,fx]
        pc=(kinv@np.stack([xx.ravel()+.5,yy.ravel()+.5,np.ones(h*w)]))*depth.ravel()
        pose=np.eye(4);pose[:3,:3]=rotations[index];pose[:3,3]=poses[index,:3]
        tf=np.linalg.inv(first)@pose@ext
        world=tf[:3,:3]@pc+tf[:3,3,None]
        valid=np.isfinite(depth.ravel())&(depth.ravel()>cfg.min_depth)&(depth.ravel()<cfg.max_depth)
        finite=np.nan_to_num(world,nan=1e10,posinf=1e10,neginf=-1e10)
        row=(m.gs//2-np.trunc(finite[0]/m.cs)).astype(np.int64)
        col=(m.gs//2-np.trunc(finite[1]/m.cs)).astype(np.int64)
        height=np.trunc(finite[2]/m.cs).astype(np.int64)
        valid &= (world[2]>0)&(row>=0)&(row<m.gs)&(col>=0)&(col<m.gs)&(height>=0)&(height<m.occupied_ids.shape[2])
        voxel=np.full(h*w,-1,np.int64);ids=np.flatnonzero(valid)
        voxel[ids]=m.occupied_ids[row[ids],col[ids],height[ids]]
        old_labels=np.full(h*w,-1,np.int32);mapped=voxel>=0;old_labels[mapped]=h5_winner[voxel[mapped]]
        blob=connection.execute('SELECT image FROM Data WHERE id=?',(frame,)).fetchone()[0]
        original=cv2.imdecode(np.frombuffer(blob,np.uint8),cv2.IMREAD_COLOR)
        image_matches_database=bool(original is not None and np.array_equal(original,rgb[:,:,::-1]))
        per_class={}
        for i,name in enumerate(names):
            sel=source_labels.ravel()==i;v=sel&valid;kept=v&mapped
            per_class[name]=dict(source_pixels=int(sel.sum()),valid_depth_projected_pixels=int(v.sum()),
                unique_projected_xy=len(np.unique(np.column_stack([row[v],col[v]]),axis=0)),
                h5_existing_voxel_pixels=int(kept.sum()),h5_same_class_pixels=int((kept&(old_labels==i)).sum()))
        record=dict(frame=frame,rgb_equals_database=image_matches_database,
                    feature_shape=list(features.shape),classes=per_class,rois=[])
        for target,box in rois.get(str(frame),{}).items():
            x0,y0,x1,y1=box;mask=(xx>=x0)&(xx<x1)&(yy>=y0)&(yy<y1);selected=mask.ravel()&valid
            points=np.unique(np.column_stack([row[selected],col[selected]]),axis=0)
            region=dict(name=target,box_xyxy=box,valid_depth_fraction=float((selected.reshape(h,w)[mask]).mean()),
                source_class_pixels={name:int(((source_labels==i)&mask).sum()) for i,name in enumerate(names)},
                projected_xy_median_rc=np.median(points,axis=0).tolist() if len(points) else None,
                h5_labels_under_roi={name:int((selected&(old_labels==i)).sum()) for i,name in enumerate(names)})
            record['rois'].append(region);roi_panels.append((frame,target,points))
        reports.append(record)
        colored=np.array([palette[n] for n in names],np.uint8)[source_labels]
        pair=np.concatenate([rgb,colored],axis=1)
        cv2.imwrite(str(out/(str(frame)+'_rgb_and_labels.png')),cv2.cvtColor(pair,cv2.COLOR_RGB2BGR))
        np.savez_compressed(out/(str(frame)+'_source_labels.npz'),labels=source_labels,names=np.array(names))
        print('Checked frame '+str(frame),flush=True)
    connection.close()
    descriptor=dict(data=str(data),frames=reports,notes=[
        'Diagnostic frames/ROIs never enter map generation.',
        'All depth pixels are probed; counts do not replay random builder subsampling.',
        'ROI footprints locate image evidence; they are not ground-truth object segmentations.'])
    (out/'report.json').write_text(json.dumps(descriptor,indent=2))
    if roi_panels:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        rmin,rmax=int(m.grid_pos[:,0].min()),int(m.grid_pos[:,0].max())
        cmin,cmax=int(m.grid_pos[:,1].min()),int(m.grid_pos[:,1].max())
        background=np.full((rmax-rmin+1,cmax-cmin+1),235,np.uint8)
        background[m.grid_pos[:,0]-rmin,m.grid_pos[:,1]-cmin]=195
        fig,axes=plt.subplots(1,len(roi_panels),figsize=(4*len(roi_panels),5),squeeze=False)
        for ax,(frame,target,points) in zip(axes.flat,roi_panels):
            ax.imshow(background,cmap='gray',vmin=0,vmax=255)
            q=m.grid_pos[h5_winner==names.index(target)]
            ax.scatter(q[:,1]-cmin,q[:,0]-rmin,s=4,c='red',label='H5 class candidates')
            if len(points):ax.scatter(points[:,1]-cmin,points[:,0]-rmin,s=4,c='blue',label='source ROI depth footprint')
            ax.set_title(str(frame)+' '+target);ax.axis('off');ax.legend(fontsize=7,loc='lower right')
        fig.tight_layout();fig.savefig(out/'roi_projection_comparison.png',dpi=160);plt.close(fig)
    validate_map_snapshot(data,m.map_save_path,require=True,cfg=cfg)
    print('Saved diagnosis: '+str(out/'report.json'),flush=True)


if __name__=='__main__':main()
