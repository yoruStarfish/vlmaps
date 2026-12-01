"""Build a depth-only geometry sidecar and preview its effect on an existing map.

No reference/database is used for generation or deletion. Optional reference
evaluation happens after the independent candidate has been saved.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import yaml

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from vlmaps.utils.depth_occupancy import build_depth_occupancy, veto_obstacles


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=root/'dataset')
    parser.add_argument('--config',type=Path,default=root/'vlmapsSrc/config/map_config/vlmap_tracer_visual.yaml')
    parser.add_argument('--options',type=Path,default=root/'vlmapsSrc/config/depth_occupancy.yaml')
    parser.add_argument('--output-dir',type=Path,default=root/'temp/depth_occupancy_candidate')
    parser.add_argument('--baseline',type=Path,default=root/'obstacle_map_visual_slam.png')
    parser.add_argument('--reference',type=Path)
    parser.add_argument('--force',action='store_true')
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text()); options=yaml.safe_load(args.options.read_text())
    out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'candidate.png').resolve()==args.baseline.resolve():
        parser.error('Candidate must not overwrite the original image')
    cache=build_depth_occupancy(args.data,cfg,options,out,force=args.force)
    import h5py
    with h5py.File(args.data/'vlmap/vlmaps.h5df','r') as f:
        occupied=f['occupied_ids'][:]
    heights=np.arange(occupied.shape[2])*cfg['cell_size']
    raw=np.any(occupied[:,:,(heights>.35)&(heights<1.5)]>0,axis=2)
    rr,cc=np.where(raw); origin=(int(rr.min()),int(cc.min()))
    baseline=cv2.imread(str(args.baseline),0)
    if baseline is None or baseline.shape!=(rr.max()-rr.min()+1,cc.max()-cc.min()+1):
        raise ValueError('Baseline does not match the H5 geometry crop')
    original=baseline<128
    with np.load(cache,allow_pickle=False) as f:
        meta={k:float(f[k]) for k in ['x_min','y_min','resolution']}
        confidence={k:f[k] for k in ['probability','hit_frames','free_frames']} if 'probability' in f else None
        result,can_clear=veto_obstacles(original,f['occupancy'],meta,cfg,origin,options['veto'],confidence)
        native=json.loads(str(f['native_metadata']))
    cv2.imwrite(str(out/'candidate.png'),np.where(result,0,255).astype(np.uint8))
    def small(mask):
        _,_,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        return int(np.count_nonzero(stats[1:,cv2.CC_STAT_AREA]<options['veto']['min_fragment_cells']))
    report=dict(input_source='raw depth + calibrated camera + base poses; no database or reference input',
        generation_uses_reference=False,generation_uses_semantics=False,cache=str(cache),native=native,
        options=options,crop_origin=origin,original_cells=int(original.sum()),candidate_cells=int(result.sum()),
        removed_cells=int((original&~result).sum()),added_cells=int((result&~original).sum()),
        original_small_components=small(original),candidate_small_components=small(result),
        h5_modified=False,preview_only=True)
    if report['added_cells'] or report['candidate_small_components']>report['original_small_components']:
        raise AssertionError('Candidate added obstacles or new small fragments')
    aligned=None
    if args.reference:
        from refine_geometry_evidence import evaluate
        aligned,metrics=evaluate(args.reference,original,result,origin,cfg,np.loadtxt(args.data/'poses.txt')[0])
        report.update(metrics)
        report['passes_reference_guard']=(metrics['removed_on_reference_occupied_cells']==0
            and metrics['candidate_obstacles_in_reference_free_far_from_walls']
                <metrics['original_obstacles_in_reference_free_far_from_walls'])
    (out/'report.json').write_text(json.dumps(report,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    images=[baseline,np.where(result,0,255),np.where(original&~result,0,255)]
    titles=['Original processed VLMap','Depth evidence candidate','Removed original obstacle cells']
    if aligned is not None: images.append(aligned);titles.append('Reference (evaluation only)')
    fig,axs=plt.subplots(1,len(images),figsize=(4*len(images),5))
    for ax,image,title in zip(axs,images,titles):
        ax.imshow(image,cmap='gray',vmin=0,vmax=255,interpolation='nearest');ax.set_title(title,fontsize=10);ax.axis('off')
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=170);plt.close(fig)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__': main()
