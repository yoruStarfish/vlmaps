"""物件層：補 LSeg 認不到的小物件。由 application/build_consistent_vlmap.py 第 4 步呼叫。

流程（本檔由上到下）：
  1. 偵測  Grounding DINO 找框 → SAM 2 取輪廓 → 深度投影到地圖座標
  2. 過濾  同類合併；要被多個視角、從不同位置看到才保留
  3. 存檔  results/object_layer/ 的 objects.json、object_map.png、sources/
  4. 查詢  導航時由 VLMapTracer.get_pos 使用

要找的類別寫在 build_consistent_vlmap.py 的 OBJECT_CLASSES；
過濾門檻與數量限制寫在地圖設定 YAML 的 object_layer。
座標與 VLMap 相同：第一個 keyframe 的 base 為原點（x 前、y 左）。
"""
import json
from pathlib import Path
import pickle

import cv2
import numpy as np
from omegaconf import OmegaConf

DINO_ID = 'IDEA-Research/grounding-dino-tiny'
DINO_REVISION = 'a2bb814dd30d776dcf7e30523b00659f4f141c71'
SAM_ID = 'facebook/sam2.1-hiera-base-plus'
ALIASES = {'extinguisher': 'fire extinguisher', 'cooker': 'rice cooker'}
DEFAULTS = dict(box_threshold=.25, merge_radius=.5, min_views=5, min_score=.35,
                min_spread=.3, conflict_radius=.3, max_instances={})


# ===== 1. 偵測 =====
def match_label(label, classes):
    """Return the one class a DINO phrase refers to, or None when ambiguous."""
    label = label.strip()
    found = [c for c in classes if c in label]
    if not found and ALIASES.get(label) in classes:
        found = [ALIASES[label]]
    return found[0] if len(found) == 1 else None


def box_iou(a, b):
    w = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union > 0 else 0.


def mask_points(depth, mask, K, cam_tf, min_depth, max_depth, band=0.25):
    """Back-project an eroded mask, keeping only depths near its median."""
    inner = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    inner &= np.isfinite(depth) & (depth > min_depth) & (depth < max_depth)
    v, u = np.nonzero(inner)
    if len(u) < 30:
        return None
    z = depth[v, u]
    # Mixed foreground/background pixels would smear the object along the ray.
    keep = np.abs(z - np.median(z)) < band
    u, v, z = u[keep][::4], v[keep][::4], z[keep][::4]
    local = np.stack([(u+.5-K[0, 2])/K[0, 0]*z, (v+.5-K[1, 2])/K[1, 1]*z, z], 1)
    return (local @ cam_tf[:3, :3].T + cam_tf[:3, 3]).astype(np.float32)


def camera_transforms(poses, cfg):
    from vlmaps.map.map import Map
    from vlmaps.utils.mapping_utils import cvt_pose_vec2tf
    model = Map(cfg)
    base, to_base = model.base2cam_tf, model.base_transform
    tfs = [to_base @ cvt_pose_vec2tf(p) @ np.linalg.inv(to_base) for p in poses]
    first = np.linalg.inv(tfs[0])
    # Same chain as VLMapBuilder: inv(first base) @ base @ base_transform @ base2cam.
    return [first @ t @ to_base @ base for t in tfs]


def detect(images, ids, tfs, K, cfg, classes, box_threshold):
    import torch
    from PIL import Image
    from transformers import (AutoProcessor, AutoModelForZeroShotObjectDetection,
                              Sam2Model, Sam2Processor)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    processor = AutoProcessor.from_pretrained(DINO_ID, revision=DINO_REVISION)
    dino = AutoModelForZeroShotObjectDetection.from_pretrained(
        DINO_ID, revision=DINO_REVISION).to(device).eval()
    sam_processor = Sam2Processor.from_pretrained(SAM_ID)
    sam = Sam2Model.from_pretrained(SAM_ID).to(device).eval()
    prompt = '. '.join(classes) + '.'
    detections = []
    skipped = dict(ambiguous_label=0, huge_box=0, no_depth_in_range=0)
    for n, (node, tf) in enumerate(zip(ids, tfs)):
        image = Image.open(images/'rgb'/f'{node}.png').convert('RGB')
        depth = np.load(images/'depth'/f'{node}.npy')
        inputs = processor(images=image, text=prompt, return_tensors='pt').to(device)
        with torch.inference_mode():
            outputs = dino(**inputs)
        result = processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=box_threshold,
            text_threshold=box_threshold, target_sizes=[image.size[::-1]])[0]
        boxes = []
        for box, score, label in zip(result['boxes'].cpu().tolist(),
                                     result['scores'].cpu().tolist(), result['text_labels']):
            name = match_label(label, classes)
            if name is None:
                skipped['ambiguous_label'] += 1
            elif (box[2]-box[0])*(box[3]-box[1]) > .35*image.width*image.height:
                skipped['huge_box'] += 1
            else:
                boxes.append(dict(box=box, score=score, name=name))
        # One image region cannot be two objects: keep the strongest label.
        unique = []
        for b in sorted(boxes, key=lambda b: -b['score']):
            if all(box_iou(b['box'], u['box']) < .7 for u in unique):
                unique.append(b)
        if unique:
            sam_inputs = sam_processor(images=image, input_boxes=[[u['box'] for u in unique]],
                                       return_tensors='pt').to(device)
            with torch.inference_mode():
                sam_out = sam(**sam_inputs, multimask_output=False)
            masks = sam_processor.post_process_masks(
                sam_out.pred_masks.cpu(), sam_inputs['original_sizes'].cpu())[0][:, 0].numpy()
            for u, mask in zip(unique, masks):
                points = mask_points(depth, mask > 0, K, tf, float(cfg.min_depth), float(cfg.max_depth))
                if points is None:
                    skipped['no_depth_in_range'] += 1
                    continue
                detections.append(dict(**u, frame=int(node), points=points,
                    center=np.median(points, axis=0), camera_xy=tf[:2, 3].copy()))
        if n % 50 == 49 or n == len(ids)-1:
            print(f'偵測 {n+1}/{len(ids)}，累積 {len(detections)} 筆', flush=True)
    return detections, skipped


# ===== 2. 過濾 =====
def associate(detections, radius):
    """Greedy per-class grouping by horizontal distance, strongest detections first."""
    tracks = []
    for det in sorted(detections, key=lambda d: -d['score']):
        near = [t for t in tracks if t['name'] == det['name']
                and np.linalg.norm(t['center'][:2] - det['center'][:2]) < radius]
        if near:
            track = min(near, key=lambda t: np.linalg.norm(t['center'][:2] - det['center'][:2]))
            track['members'].append(det)
        else:
            # The strongest member anchors the track so it cannot drift along a wall.
            tracks.append(dict(name=det['name'], center=det['center'], members=[det]))
    return tracks


def judge_tracks(tracks, min_views, min_score, min_spread, conflict_radius, max_instances):
    """Mark each track accepted, or record why it was rejected."""
    for t in tracks:
        frames = {}
        for d in t['members']:
            frames[d['frame']] = max(frames.get(d['frame'], 0.), d['score'])
        cams = np.array([d['camera_xy'] for d in t['members']])
        t['views'] = len(frames)
        t['top_score'] = float(np.mean(sorted(frames.values())[-5:]))
        t['evidence'] = float(sum(frames.values()))
        t['spread_m'] = float(np.linalg.norm(np.ptp(cams, axis=0)))
        t['rejected'] = None
        if t['views'] < min_views:
            t['rejected'] = 'too_few_views'
        elif t['spread_m'] < min_spread:
            t['rejected'] = 'single_viewpoint'
        elif t['top_score'] < min_score:
            t['rejected'] = 'low_score'
    kept = []
    # Rank by detection quality, not view count: generic labels (bowl, bucket)
    # fire on many objects and would outvote the right class by sheer views.
    for t in sorted(tracks, key=lambda t: -t['top_score']):
        if t['rejected']:
            continue
        # One physical place gets one class, and a limited class one instance.
        rival = next((k for k in kept if k['name'] != t['name']
                      and np.linalg.norm(k['center'] - t['center']) < conflict_radius), None)
        if rival:
            t['rejected'] = 'weaker_than_' + rival['name']
        elif sum(k['name'] == t['name'] for k in kept) >= max_instances.get(t['name'], 10**9):
            t['rejected'] = 'over_instance_limit'
        else:
            kept.append(t)
    return tracks


# ===== 3. 存檔 =====
def to_cells(points, gs, cs):
    from vlmaps.utils.mapping_utils import base_pos2grid_id_3d
    return [tuple(base_pos2grid_id_3d(gs, cs, *p)[:2]) for p in points]


def draw_legend(canvas, marks):
    """Numbered markers on the map and a side table; map(x, y) matches RViz."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    badges = []
    for number, _, color, at, _, _ in marks:
        # Move each badge to a free spot so that neighbours do not cover each other.
        for dx, dy in [(r*np.cos(a), r*np.sin(a)) for r in (34, 58, 82)
                       for a in np.radians([-45, -135, 45, 135, 0, 180, -90, 90])]:
            spot = (int(at[0]+dx), int(at[1]+dy))
            if all(np.hypot(spot[0]-b[0], spot[1]-b[1]) > 32 for b in badges):
                break
        badges.append(spot)
        cv2.line(canvas, at, spot, color, 2, cv2.LINE_AA)
        cv2.circle(canvas, spot, 15, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, spot, 15, (0, 0, 0), 1, cv2.LINE_AA)
        size = cv2.getTextSize(str(number), font, .55, 2)[0]
        cv2.putText(canvas, str(number), (spot[0]-size[0]//2, spot[1]+size[1]//2),
                    font, .55, (0, 0, 0), 2, cv2.LINE_AA)
    panel = np.full((max(canvas.shape[0], 60+36*len(marks)), 520, 3), 255, np.uint8)
    cv2.putText(panel, 'No.  object              map (x, y) m', (14, 30), font, .55, (0, 0, 0), 1, cv2.LINE_AA)
    for line, (number, key, color, _, x, y) in enumerate(marks):
        at_y = 66+36*line
        cv2.circle(panel, (30, at_y-6), 14, color, -1, cv2.LINE_AA)
        for text, at_x in [(str(number), 22 if number > 9 else 25), (key, 66),
                           (f'({x:.2f}, {y:.2f})', 330)]:
            cv2.putText(panel, text, (at_x, at_y), font, .55, (0, 0, 0), 1, cv2.LINE_AA)
    pad = np.full((panel.shape[0]-canvas.shape[0], canvas.shape[1], 3), 255, np.uint8)
    return np.hstack([np.vstack([canvas, pad]), panel])


def write_outputs(out, data, images, tracks, cfg):
    gs, cs = int(cfg.grid_size), float(cfg.cell_size)
    crop = json.loads((data/'obstacle_crop.json').read_text())
    canvas = cv2.imread(str(data/'obstacle_map.png'))
    scale = 6
    marks = []
    canvas = cv2.resize(canvas, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    accepted = sorted([t for t in tracks if not t['rejected']], key=lambda t: (t['name'], -t['evidence']))
    objects, masks, count = [], {}, {}
    (out/'sources').mkdir(exist_ok=True)
    for old in (out/'sources').glob('*.jpg'):
        old.unlink()
    for index, t in enumerate(accepted):
        count[t['name']] = count.get(t['name'], 0) + 1
        key = f"{t['name'].replace(' ', '_')}_{count[t['name']]}"
        votes = {}
        for d in t['members']:
            for cell in set(to_cells(d['points'], gs, cs)):
                votes.setdefault(cell, set()).add(d['frame'])
        # A cell needs support from several frames, not one noisy mask.
        need = max(2, int(np.ceil(.2*t['views'])))
        cells = np.array(sorted(c for c, f in votes.items() if len(f) >= need), np.int32).reshape(-1, 2)
        masks[key] = cells
        center = np.median(np.array([d['center'] for d in t['members']]), axis=0)
        row, col = to_cells([center], gs, cs)[0]
        objects.append(dict(id=key, name=t['name'], x=round(float(center[0]), 3),
            y=round(float(center[1]), 3), z=round(float(center[2]), 3), row=row, col=col,
            cells=len(cells), views=t['views'], top_score=round(t['top_score'], 3),
            spread_m=round(t['spread_m'], 2)))
        color = tuple(int(v) for v in cv2.cvtColor(
            np.uint8([[[index*37 % 180, 220, 230]]]), cv2.COLOR_HSV2BGR)[0, 0])
        for r, c in cells:
            x, y = (c-crop['cmin'])*scale, (r-crop['rmin'])*scale
            cv2.rectangle(canvas, (int(x), int(y)), (int(x)+scale-1, int(y)+scale-1), color, -1)
        at = (int((col-crop['cmin'])*scale), int((row-crop['rmin'])*scale))
        marks.append((index+1, key, color, at, (gs/2-col)*-cs, (gs/2-row)*cs))
        # Source images with the supporting box, for manual checking.
        tiles, used = [], []
        for d in sorted(t['members'], key=lambda d: -d['score']):
            if any(abs(d['frame']-f) < 20 for f in used):
                continue
            image = cv2.imread(str(images/'rgb'/f"{d['frame']}.png"))
            x0, y0, x1, y1 = map(int, d['box'])
            cv2.rectangle(image, (x0, y0), (x1, y1), (0, 0, 255), 3)
            cv2.putText(image, f"{key} node {d['frame']} {d['score']:.2f}", (8, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 255), 2)
            tiles.append(cv2.resize(image, (320, 240)))
            used.append(d['frame'])
            if len(tiles) == 4:
                break
        tiles += [np.zeros((240, 320, 3), np.uint8)]*(4-len(tiles))
        cv2.imwrite(str(out/'sources'/f'{key}.jpg'), np.hstack(tiles))
    cv2.imwrite(str(out/'object_map.png'), draw_legend(canvas, marks))
    np.savez_compressed(out/'object_masks.npz', **masks)
    return objects


# ===== 建立（建圖腳本的入口） =====
def build_object_layer(data_dir, cfg, classes):
    """Detect (or reuse cached detections), filter and save <data_dir>/object_layer."""
    from vlmaps.utils.pose_snapshot import validate_pose_snapshot, snapshot_image_root
    data = Path(data_dir).resolve()
    out = data/'object_layer'
    options = dict(DEFAULTS)
    if cfg.get('object_layer'):
        options.update(OmegaConf.to_container(cfg.object_layer, resolve=True))
    unknown = set(options)-set(DEFAULTS)
    limits = dict(options['max_instances'] or {})
    if unknown or set(limits)-set(classes):
        raise ValueError(f'object_layer 設定有誤：未知欄位 {unknown or "無"}，'
                         f'未偵測的類別 {set(limits)-set(classes) or "無"}')
    info = validate_pose_snapshot(data, require=True)
    images = snapshot_image_root(data)
    out.mkdir(parents=True, exist_ok=True)

    # Only things that change raw detections invalidate the cache, so filter
    # thresholds can be retuned without running the models again.
    signature = dict(poses=info['poses_sha256'], classes=list(classes),
                     box_threshold=options['box_threshold'], dino=DINO_REVISION, sam=SAM_ID,
                     K=np.array(cfg.cam_calib_mat).reshape(3, 3).tolist(),
                     extrinsic=OmegaConf.to_container(cfg.pose_info),
                     depth=[float(cfg.min_depth), float(cfg.max_depth)])
    cache = out/'detections.pkl'
    saved = pickle.loads(cache.read_bytes()) if cache.exists() else None  # written here only
    if saved is None or saved['signature'] != signature:
        tfs = camera_transforms(np.loadtxt(data/'poses.txt'), cfg)
        K = np.array(cfg.cam_calib_mat).reshape(3, 3)
        detections, skipped = detect(images, info['node_ids'], tfs, K, cfg,
                                     list(classes), options['box_threshold'])
        saved = dict(signature=signature, detections=detections, skipped=skipped)
        cache.write_bytes(pickle.dumps(saved))
    else:
        print('物件層：使用快取的偵測結果', flush=True)

    tracks = judge_tracks(associate(saved['detections'], options['merge_radius']),
                          options['min_views'], options['min_score'], options['min_spread'],
                          options['conflict_radius'], limits)
    objects = write_outputs(out, data, images, tracks, cfg)
    rejected = [dict(name=t['name'], x=round(float(t['center'][0]), 2), y=round(float(t['center'][1]), 2),
                     views=t['views'], top_score=round(t['top_score'], 3), reason=t['rejected'])
                for t in tracks if t['rejected']]
    report = dict(session=str(data.parent), signature=signature, filters=options,
                  detections=len(saved['detections']), skipped=saved['skipped'],
                  objects=objects, rejected=rejected)
    (out/'objects.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))
    for name in classes:
        found = [o for o in objects if o['name'] == name]
        print(f'  {name:18s} {len(found)} 個 ' + '  '.join(
            f"({o['x']:.2f}, {o['y']:.2f}) {o['views']}視角" for o in found), flush=True)
    return out


# ===== 4. 查詢（導航使用） =====
class LayerBoxes(list):
    """Bounding boxes of verified objects; they are exempt from the small-area filter."""


def canonical(name):
    return ' '.join(str(name).replace('_', ' ').split()).casefold()


class ObjectLayer:
    def __init__(self, classes, instances):
        self.classes = [canonical(c) for c in classes]
        self.instances = instances  # canonical name -> list of dicts

    @classmethod
    def load(cls, data_dir, grid_size, cell_size):
        """Return the layer of data_dir, or None when there is none. Raise on mismatch."""
        data_dir = Path(data_dir)
        folder = data_dir/'object_layer'
        if not (folder/'objects.json').exists():
            return None
        report = json.loads((folder/'objects.json').read_text())
        snapshot = data_dir/'poses_source.json'
        if (not snapshot.exists() or report['signature']['poses']
                != json.loads(snapshot.read_text())['poses_sha256']):
            raise ValueError(f'物件層與地圖姿態不符，請對該資料夾重跑 build_consistent_vlmap.py：{folder}')
        instances = {}
        with np.load(folder/'object_masks.npz') as masks:
            for item in report['objects']:
                row = int(grid_size/2 - int(item['x']/cell_size))
                col = int(grid_size/2 - int(item['y']/cell_size))
                # Stored x/y are rounded to millimetres, hence one cell of slack.
                if abs(row-item['row']) > 1 or abs(col-item['col']) > 1:
                    raise ValueError(f'物件層的格子大小與目前地圖不同：{folder}')
                geometry = instance_geometry(masks[item['id']])
                if geometry is not None:
                    contour, center, bbox, cells = geometry
                    instances.setdefault(canonical(item['name']), []).append(dict(
                        item, contour=contour, center=center, bbox=bbox, core=cells))
        return cls(report['signature']['classes'], instances)

    def find(self, name):
        return self.instances.get(canonical(name), [])

    def get_pos(self, name):
        """Same shape as VLMap.get_pos, or None so the caller falls back to LSeg."""
        found = self.find(name)
        if not found:
            return None
        return ([o['contour'].copy() for o in found], [list(o['center']) for o in found],
                LayerBoxes(list(o['bbox']) for o in found))


def instance_geometry(cells):
    """Outline the largest connected patch of an object's (row, col) cells."""
    cells = np.asarray(cells, np.int64).reshape(-1, 2)
    if not len(cells):
        return None
    origin = cells.min(0) - 2
    local = cells - origin
    mask = np.zeros(local.max(0) + 3, np.uint8)
    mask[local[:, 0], local[:, 1]] = 1
    # One cell of dilation joins diagonal gaps and gives every patch an area.
    grown = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    _, labels = cv2.connectedComponents(grown)
    support = np.bincount(labels[local[:, 0], local[:, 1]])
    patch = (labels == support.argmax()).astype(np.uint8)
    core = cells[patch[local[:, 0], local[:, 1]] > 0]
    # Convex hull of the cell corners: tracing pixel outlines self-intersects at
    # one-cell necks, and navigation rejects such polygons.
    corners = core[:, None, :] + np.array([[-.5, -.5], [-.5, .5], [.5, -.5], [.5, .5]])
    contour = cv2.convexHull(corners.reshape(-1, 2).astype(np.float32)).reshape(-1, 2).astype(float)
    # float32 is exact here: half-integers far below its precision limit.
    center = core.mean(0)
    low, high = contour.min(0), contour.max(0)
    return (contour, [float(center[0]), float(center[1])],
            [float(low[0]), float(high[0]), float(low[1]), float(high[1])], core)
