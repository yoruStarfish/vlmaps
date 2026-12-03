"""Project VLMaps H5 semantic voxels, independently of the navigation map.

Per-class masks keep every winning voxel's XY projection. The overview shows
object labels before context surfaces, then the highest voxel in each column.
No external occupancy map, obstacle-height cutoff, or spatial filling is used.
An optional, source-bound voxel evidence file can exclude unsupported labels.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = REPO_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# 共用建圖入口的 SESSION_DIR／MAP_CONFIG；日常只需在建圖入口改一次。
from application.build_consistent_vlmap import SESSION_DIR, MAP_CONFIG

# Keep the user's selected vocabulary. CLIP also competes against "other".
categories = ["floor",
              "wall",
              "table",
              "rice cooker",
              "kettle",
              "bowl",
              "plant",
              "sandwich",
              "bucket",
              "pail",
              "fire extinguisher",
              "microwave",
              "bottle",
              "telephone"]
color_dict = {
    "floor": [0, 128, 0], "wall": [128, 0, 0], "table": [128, 0, 128],
    "rice cooker": [255, 0, 0], "kettle": [255, 0, 0], "bowl": [255, 0, 0], "sandwich": [255, 0, 0], "paper cup": [255, 255, 0],
    "bucket": [0, 190, 190], "fire extinguisher": [0, 0, 255], "microwave": [255, 165, 0], "bottle": [0, 0, 255],
    "laptop": [255, 165, 0], "rubber mallet": [128, 128, 0],
    "mallet": [0, 255, 0], "spatula": [0, 255, 255], "plate": [255, 0, 255],
    "cardboard box": [205, 133, 63], "other": [140, 140, 140],
    "telephone": [235, 80, 175],
}
UNOBSERVED, AMBIGUOUS = -1, -2
CONTEXT_CATEGORIES = ("floor", "wall", "table", "other")
color_dict.setdefault("plant", [34, 170, 70])
color_dict.setdefault("pail", [0, 150, 180])


def project_semantics(scores, grid_pos, crop, names, context_categories=CONTEXT_CATEGORIES,
                      voxel_eligible=None):
    """Return an overview, per-class XY masks, and projection counts.

    Classes compete within each 3D voxel as in VLMap.index_map(). Exact ties
    abstain. Projection keeps all class masks, including objects below another
    class at the same XY. An overview can show only one color per XY: object
    labels take precedence over context surfaces, then higher voxels win.
    These are language predictions, not verified object detections/occupancy.
    Optional voxel eligibility excludes explicitly rejected predictions while
    preserving the observed footprint. It never supplies replacement labels.
    """
    scores = np.asarray(scores)
    pos = np.asarray(grid_pos)
    if (scores.ndim != 2 or pos.ndim != 2 or pos.shape[1] != 3
            or scores.shape != (len(pos), len(names)) or len(names) < 2
            or len(set(names)) != len(names) or not np.isfinite(scores).all()
            or not np.isfinite(pos).all() or not np.equal(pos, np.trunc(pos)).all()):
        raise ValueError("Require finite matching voxel scores, integer positions and unique categories")
    rmin, rmax, cmin, cmax = crop
    if any(int(v) != v for v in crop) or rmax < rmin or cmax < cmin:
        raise ValueError("Invalid semantic crop")
    height, width = rmax-rmin+1, cmax-cmin+1
    row = pos[:, 0].astype(np.int64)-rmin
    col = pos[:, 1].astype(np.int64)-cmin
    inside = (row >= 0) & (row < height) & (col >= 0) & (col < width)
    if not inside.all():
        raise ValueError("Semantic crop would discard H5 voxels; use their complete XY bounds")
    flat = row*width+col
    observed = np.zeros(height*width, bool)
    observed[flat] = True
    labels = np.full(height*width, UNOBSERVED, np.int16)
    labels[observed] = AMBIGUOUS
    winner = scores.argmax(axis=1)
    best_two = np.partition(scores, -2, axis=1)[:, -2:]
    margin = best_two[:, 1]-best_two[:, 0]
    eligible = margin > 0
    if voxel_eligible is not None:
        voxel_eligible = np.asarray(voxel_eligible)
        if voxel_eligible.shape != (len(pos),) or voxel_eligible.dtype != np.bool_:
            raise ValueError("Voxel eligibility must be one boolean per H5 voxel")
        eligible &= voxel_eligible
    masks = np.zeros((len(names), height*width), bool)
    masks[winner[eligible], flat[eligible]] = True
    # General display layers: foreground objects remain visible above the
    # supporting table/floor/wall context; no class is manufactured here.
    tier = np.array([name not in context_categories for name in names], np.int8)[winner]
    best_tier = np.full(height*width, -1, np.int8)
    np.maximum.at(best_tier, flat[eligible], tier[eligible])
    selected = eligible & (tier == best_tier[flat])
    best_z = np.full(height*width, -np.inf)
    np.maximum.at(best_z, flat[selected], pos[selected, 2])
    selected &= pos[:, 2] == best_z[flat]
    best_margin = np.full(height*width, -np.inf)
    np.maximum.at(best_margin, flat[selected], margin[selected])
    selected &= margin == best_margin[flat]
    low = np.full(height*width, len(names), np.int32)
    high = np.full(height*width, -1, np.int32)
    np.minimum.at(low, flat[selected], winner[selected])
    np.maximum.at(high, flat[selected], winner[selected])
    unique = (high >= 0) & (low == high)
    labels[unique] = high[unique]
    stats = []
    for i, name in enumerate(names):
        stats.append(dict(name=name, winning_voxels=int(((winner == i) & eligible).sum()),
                          projected_cells=int(masks[i].sum()),
                          overview_cells=int((labels == i).sum()),
                          hidden_in_overview_cells=int((masks[i] & (labels != i)).sum())))
    return labels.reshape(height, width), masks.reshape(len(names), height, width), observed.reshape(height, width), stats


def palette_for(names):
    import colorsys
    palette = {}
    used = set()
    for i, name in enumerate(names):
        color = color_dict.get(name)
        offset = 0
        # Duplicate RGBs would make two recognized classes indistinguishable.
        while color is None or tuple(color) in used:
            color = [round(x*255) for x in colorsys.hsv_to_rgb(
                ((i+offset)*.61803398875) % 1, .7, .85)]
            offset += 1
        palette[name] = color
        used.add(tuple(color))
    return palette


def render_labels(labels, names, palette):
    # Other/unknown/ambiguous remain available in arrays, not presentation.
    canvas = np.full((*labels.shape, 3), 255, np.uint8)
    for class_id, name in enumerate(names):
        if name == 'other':
            continue
        canvas[labels == class_id] = palette[name]
    return canvas


def print_semantic_summary(stats, output, verbose=False):
    print("分割圖已儲存："+str(output/"segmentation_map.png"), flush=True)
    print("總覽圖語意（有出現不代表辨識正確）：", flush=True)
    displayed_stats = [row for row in stats if row['name'] != 'other']
    width = max((len(row['name']) for row in displayed_stats), default=0)
    for row in displayed_stats:
        if row['overview_cells']:
            status = "有出現"
        elif row['projected_cells']:
            status = "未出現（僅獨立類別圖有）"
        else:
            status = "未出現"
        print(f"  {row['name']:<{width}}  {status}", flush=True)
    if verbose:
        for row in stats:
            print(json.dumps(row), flush=True)


def load_voxel_evidence(path, grid_pos, names, source_map):
    """Accept explicit exclusions only for the exact H5 and class vocabulary.

    This never relocates voxels, supplies a missing category, or changes H5.
    The producer must describe its verification policy in metadata.
    """
    source_map = Path(source_map).resolve()
    with np.load(path, allow_pickle=False) as evidence:
        positions = evidence['grid_pos']
        keep = evidence['keep_voxels']
        metadata = json.loads(str(evidence['metadata_json'].item()))
    stat = source_map.stat()
    if (positions.shape != np.asarray(grid_pos).shape or not np.array_equal(positions, grid_pos)
            or keep.shape != (len(grid_pos),) or keep.dtype != np.bool_
            or metadata.get('categories') != list(names)
            or metadata.get('source_map') != str(source_map)
            or metadata.get('source_size') != stat.st_size
            or metadata.get('source_mtime_ns') != stat.st_mtime_ns
            or not isinstance(metadata.get('policy'), dict)):
        raise ValueError("Voxel evidence does not match this H5, vocabulary, or verification policy")
    return keep, metadata


def save_outputs(output, labels, masks, observed, names, palette):
    """Write segmentation_map.png (with legend), class_masks/ and class_overlays/."""
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    output.mkdir(parents=True, exist_ok=True)
    for directory in ["class_masks", "class_overlays"]:
        (output/directory).mkdir(exist_ok=True)
        # Class numbers shift when the vocabulary changes, so drop old images first.
        for old in (output/directory).glob('[0-9][0-9]_*.png'):
            old.unlink()
    for i, name in enumerate(names):
        if name == 'other':
            continue
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_") or "class"
        slug = f"{i:02d}_{slug}.png"
        overlay = np.full((*observed.shape, 3), 255, np.uint8)
        overlay[masks[i]] = palette[name]
        if (not cv2.imwrite(str(output/"class_masks"/slug), masks[i].astype(np.uint8)*255)
                or not cv2.imwrite(str(output/"class_overlays"/slug), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))):
            raise OSError("Could not write class mask: "+name)
    handles = [patches.Patch(color=np.array(palette[name])/255, label=name) for name in names if name != 'other']
    fig, ax = plt.subplots(figsize=(10, 10), dpi=160)
    ax.imshow(render_labels(labels, names, palette), interpolation="nearest")
    ax.set_title("VLMaps H5 semantic projection")
    ax.axis("off")
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, .5))
    fig.savefig(output/"segmentation_map.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--config", type=Path, default=MAP_CONFIG)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--session", type=Path,
                        help=f"本次收集資料夾，讀取其中 results/；預設共用建圖入口：{SESSION_DIR}")
    inputs.add_argument("--data", type=Path, help="直接指定已建好 H5 的資料夾，例如 dataset_optimized")
    parser.add_argument("--output", type=Path, help="Default: DATA/segmentation")
    parser.add_argument("--categories", nargs="+", help="Override the selected vocabulary")
    parser.add_argument("--verbose", action="store_true", help="Also print detailed per-class JSON statistics")
    parser.add_argument("--voxel-evidence", type=Path,
                        help="Optional source-bound NPZ with verified voxel exclusions; does not edit H5")
    parser.add_argument("--context-categories", nargs="+", default=list(CONTEXT_CATEGORIES),
                        help="Overview context surfaces below object labels; class masks are unaffected")
    args = parser.parse_args(argv)
    data = args.data if args.data is not None else (args.session or SESSION_DIR)/'results'
    if not data.is_absolute():
        data = WORKSPACE/data
    args.data = data.resolve()
    args.output = (args.output or args.data/'segmentation').resolve()
    return parser, args


def main():
    parser, args = parse_args()
    data = args.data
    source = data/'vlmap/vlmaps.h5df'
    print(f'語意地圖來源：{source}', flush=True)
    print(f'分割圖輸出：  {args.output}', flush=True)
    if not source.is_file():
        parser.error(f'找不到已建好的 H5：{source}；請先完成 build_consistent_vlmap.py 建圖')
    from omegaconf import OmegaConf
    from vlmaps.utils.pose_snapshot import validate_map_snapshot
    cfg = OmegaConf.load(args.config)
    names = list(args.categories or categories)
    if not names or len(set(names)) != len(names):
        parser.error("Use unique, nonempty category names")
    names = [name for name in names if name != "other"]+["other"]
    if len(names) < 2:
        parser.error("Specify at least one category besides other")
    from vlmaps.map.vlmap import VLMap
    model = VLMap(cfg, str(data))
    model.load_map(str(data))
    validate_map_snapshot(data, model.map_save_path,
                          require=cfg.get("pose_validation", {}).get("require_snapshot", False), cfg=cfg)
    model._init_clip()
    scores = model.init_categories(names)
    # Normalize across voxel heights; this does not alter each voxel's winner.
    norms = np.linalg.norm(model.grid_feat, axis=1, keepdims=True)
    scores = np.divide(scores, norms, out=np.zeros_like(scores), where=norms > 1e-12)
    pos = model.grid_pos
    if len(pos) == 0:
        raise ValueError("H5 has no semantic voxels")
    crop = (int(pos[:,0].min()), int(pos[:,0].max()), int(pos[:,1].min()), int(pos[:,1].max()))
    voxel_eligible = None
    if args.voxel_evidence:
        voxel_eligible, _ = load_voxel_evidence(args.voxel_evidence, pos, names, model.map_save_path)
    labels, masks, observed, stats = project_semantics(scores, pos, crop, names, args.context_categories,
                                                      voxel_eligible=voxel_eligible)
    # Query-vs-other is diagnostic only. It never fills a missing segmentation
    # class or claims a detector has found a real-world object.
    other = names.index("other")
    for i, row in enumerate(stats):
        query = scores[:,i] > scores[:,other] if i != other else np.zeros(len(scores), bool)
        row['query_vs_other_voxels'] = int(query.sum())
        row['query_vs_other_cells'] = len(np.unique(pos[query,:2], axis=0))
    validate_map_snapshot(data, model.map_save_path,
                          require=cfg.get("pose_validation", {}).get("require_snapshot", False), cfg=cfg)
    output = args.output
    save_outputs(output, labels, masks, observed, names, palette_for(names))
    print_semantic_summary(stats, output, verbose=args.verbose)


if __name__ == "__main__":
    main()
