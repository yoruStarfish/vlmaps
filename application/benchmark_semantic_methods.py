"""Offline semantic comparison. Evaluation boxes never control inference.

Runs full-image LSeg, fixed sliding-window LSeg (equal scale weights), and
Grounding DINO. Writes diagnostic predictions only; never opens H5 for writing.
Box pixel fractions are coverage proxies, not segmentation accuracy. Negatives
are manually reviewed background rectangles, not every unannotated pixel.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
TARGETS = ['bucket', 'paper cup', 'bowl', 'fire extinguisher']
DINO_ID = 'IDEA-Research/grounding-dino-tiny'
DINO_REVISION = 'a2bb814dd30d776dcf7e30523b00659f4f141c71'


def sliding_windows(width, height, tile_width, tile_height, stride_fraction=.75):
    """Fixed spatial grid with border coverage, independent of annotations."""
    if min(width, height, tile_width, tile_height) <= 0 or not 0 < stride_fraction <= 1:
        raise ValueError('Positive dimensions and stride fraction in (0, 1] required')
    tw, th = min(width, tile_width), min(height, tile_height)
    def starts(length, tile):
        return sorted(set(range(0, length-tile+1, max(1, int(tile*stride_fraction)))) | {length-tile})
    return [(x, y, x+tw, y+th) for y in starts(height, th) for x in starts(width, tw)]


def box_iou(a, b):
    a, b = np.asarray(a), np.asarray(b)
    intersection = np.maximum(0, np.minimum(a[2:], b[2:])-np.maximum(a[:2], b[:2])).prod()
    union = np.maximum(0, a[2:]-a[:2]).prod()+np.maximum(0, b[2:]-b[:2]).prod()-intersection
    return float(intersection/union) if union else 0.


def pixel_aligned_scores(scores, height, width):
    # Match builder project_point(scaled K, depth2pc(pixel + .5)).
    fh, fw = scores.shape[:2]
    x = np.clip(np.trunc((np.arange(width)+.5)*fw/width-.5).astype(int), 0, fw-1)
    y = np.clip(np.trunc((np.arange(height)+.5)*fh/height-.5).astype(int), 0, fh-1)
    return scores[y[:, None], x[None, :]]


def protected_state(data):
    result = {}
    for path in [data/'vlmap/vlmaps.h5df', *sorted(data.glob('obstacle*')),
                 *sorted((data/'vlmap').glob('obstacle*'))]:
        if path.is_file():
            st = path.stat()
            # Full hash for maps, metadata for the large feature H5.
            result[str(path)] = dict(size=st.st_size, mtime_ns=st.st_mtime_ns,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest() if path.suffix != '.h5df' else None)
    return result


def evaluate_labels(labels, names, record, targets=TARGETS):
    positives = []
    for target in record['objects']:
        x0, y0, x1, y1 = target['box']
        region = labels[y0:y1, x0:x1]
        positives.append(dict(**target, target_pixel_fraction=float((region == names.index(target['name'])).mean()),
            dominant_class=names[int(np.bincount(region.ravel(), minlength=len(names)).argmax())]))
    negatives = []
    for box in record['negative_regions']:
        x0, y0, x1, y1 = box
        region = labels[y0:y1, x0:x1]
        negatives.append(dict(box=box, pixels=int(region.size),
            target_pixel_fractions={n: float((region == names.index(n)).mean()) for n in targets}))
    return dict(positives=positives, negatives=negatives)


def evaluate_detections(detections, record, targets=TARGETS):
    positives = []
    for target in record['objects']:
        candidates = [d for d in detections if d['name'] == target['name']]
        best = max(candidates, key=lambda d: box_iou(d['box'], target['box']), default=None)
        positives.append(dict(**target, best_iou=box_iou(best['box'], target['box']) if best else 0.,
            best_detection=best))
    negatives = []
    for box in record['negative_regions']:
        x0, y0, x1, y1 = box
        covered = {n: np.zeros((y1-y0, x1-x0), bool) for n in targets}
        for det in detections:
            dx0, dy0, dx1, dy1 = det['box']
            left, top = max(x0, int(np.floor(dx0))), max(y0, int(np.floor(dy0)))
            right, bottom = min(x1, int(np.ceil(dx1))), min(y1, int(np.ceil(dy1)))
            if left < right and top < bottom:
                covered[det['name']][top-y0:bottom-y0, left-x0:right-x0] = True
        negatives.append(dict(box=box, pixels=(y1-y0)*(x1-x0),
            target_box_coverage={n: float(mask.mean()) for n, mask in covered.items()}))
    return dict(positives=positives, negatives=negatives)


def validate_records(records, data, targets=TARGETS):
    from vlmaps.utils.pose_snapshot import snapshot_image_root
    data = snapshot_image_root(data)
    for frame, record in records.items():
        image = cv2.imread(str(data/'rgb'/(frame+'.png')))
        if image is None:
            raise ValueError('Missing image '+frame)
        h, w = image.shape[:2]
        for box in [o['box'] for o in record['objects']]+record['negative_regions']:
            x0, y0, x1, y1 = box
            if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
                raise ValueError('Invalid evaluation rectangle in '+frame)
        for obj in record['objects']:
            if obj['name'] not in targets:
                raise ValueError('Unknown evaluation class')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=REPO.parent/'dataset_optimized')
    parser.add_argument('--config', type=Path, default=REPO/'config/map_config/vlmap_tracer_visual.yaml')
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--methods', nargs='+', choices=['lseg', 'dino'], default=['lseg', 'dino'])
    parser.add_argument('--targets', nargs='+', default=['bucket', 'bowl', 'fire extinguisher'],
                        help='Detector vocabulary; quote multi-word classes. Historical runs can include paper cup explicitly.')
    parser.add_argument('--lseg-scales', nargs='+', type=int, choices=[1, 2, 4], default=[1, 2, 4],
                        help='Use 1 for production full-image LSeg only; 2/4 add sliding-window checks')
    args = parser.parse_args()
    if args.lseg_scales != sorted(set(args.lseg_scales)) or args.lseg_scales[0] != 1:
        parser.error('--lseg-scales must start with 1 and contain unique increasing scales')
    import torch
    from omegaconf import OmegaConf
    from vlmaps.map.generate_segmentation_map import categories, palette_for
    from vlmaps.utils.pose_snapshot import validate_map_snapshot, snapshot_image_root

    data, out = args.data.resolve(), args.output.resolve()
    image_root = snapshot_image_root(data)
    if out == data or data in out.parents:
        raise ValueError('Keep benchmark outputs outside the active dataset')
    out.mkdir(parents=True, exist_ok=True)
    records = json.loads(args.annotations.read_text())['frames']
    validate_records(records, data, args.targets)
    cfg = OmegaConf.load(args.config)
    validate_map_snapshot(data, data/'vlmap/vlmaps.h5df', require=True, cfg=cfg)
    before = protected_state(data)
    names = [n for n in categories if n != 'other']+['other']
    palette = np.array([palette_for(names)[n] for n in names], np.uint8)
    report = dict(data=str(data), annotations=str(args.annotations.resolve()),
        annotation_sha256=hashlib.sha256(args.annotations.read_bytes()).hexdigest(), names=names,
        inference_uses_annotations=False, frames={}, limitations=[
            'Small diagnostic set selected from known failures; no general accuracy estimate.',
            'Rectangles are approximate evaluation regions, not pixel ground truth.',
            'Negative-region label coverage and detector box coverage are different metrics.',
            'Do not use absence outside annotated rectangles as a false-positive label.'])
    for frame in records:
        report['frames'][frame] = {}

    if 'lseg' in args.methods:
        from vlmaps.map.vlmap_builder import VLMapBuilder
        from vlmaps.utils.lseg_utils import get_lseg_feat
        from vlmaps.utils.clip_utils import get_text_feats_multiple_templates
        import clip
        builder = VLMapBuilder.__new__(VLMapBuilder)
        model, transform, crop, base, mean, std = builder._init_lseg()
        clip_model, _ = clip.load('ViT-B/32', device=builder.device)
        text = get_text_feats_multiple_templates(names, clip_model, 512)
        text_gpu = torch.from_numpy(text.T.copy()).to(builder.device)
        del clip_model
        torch.cuda.empty_cache()

        def infer(image):
            f = get_lseg_feat(model, image, ['example'], transform, builder.device, crop, base, mean, std)[0]
            with torch.inference_mode():
                f_gpu = torch.from_numpy(f).to(builder.device).permute(1, 2, 0)
                f_gpu = torch.nn.functional.normalize(f_gpu, dim=-1)
                scores = (f_gpu @ text_gpu).cpu().numpy()
            return pixel_aligned_scores(scores, *image.shape[:2])

        report['lseg_policy'] = dict(scales=args.lseg_scales, stride_fraction=.75,
            aggregation='mean cosine scores within each scale, then equal mean across scales',
            labels='argmax over unchanged segmentation vocabulary',
            feature_checkpoint_sha256=hashlib.sha256((REPO/'vlmaps/lseg/checkpoints/demo_e200.ckpt').read_bytes()).hexdigest())
        for frame, record in records.items():
            start = time.monotonic()
            rgb = cv2.cvtColor(cv2.imread(str(image_root/'rgb'/(frame+'.png'))), cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            full = infer(rgb)
            maps = dict(lseg_full=full.argmax(-1).astype(np.int16))
            combined = full.copy()
            for scale_count, scale in enumerate(args.lseg_scales[1:], start=2):
                total = np.zeros_like(full)
                counts = np.zeros((h, w), np.int16)
                windows = sliding_windows(w, h, w//scale, h//scale)
                for x0, y0, x1, y1 in windows:
                    total[y0:y1, x0:x1] += infer(rgb[y0:y1, x0:x1])
                    counts[y0:y1, x0:x1] += 1
                if not counts.all():
                    raise RuntimeError('Incomplete sliding-window coverage')
                combined += total/counts[..., None]
                maps['lseg_multi_'+str(scale)] = (combined/scale_count).argmax(-1).astype(np.int16)
            np.savez_compressed(out/(frame+'_labels.npz'), names=np.array(names), **maps)
            panels = [rgb]
            for method, labels in maps.items():
                report['frames'][frame][method] = evaluate_labels(labels, names, record, args.targets)
                panels.append(palette[labels])
            cv2.imwrite(str(out/(frame+'_lseg.png')), cv2.cvtColor(np.concatenate(panels, axis=1), cv2.COLOR_RGB2BGR))
            report['frames'][frame]['lseg_seconds'] = time.monotonic()-start
            (out/'lseg_report.partial.json').write_text(json.dumps(report, indent=2))
            print('LSeg complete '+frame+f' ({time.monotonic()-start:.1f}s)', flush=True)
        del model, text_gpu
        torch.cuda.empty_cache()
        (out/'lseg_report.json').write_text(json.dumps(report, indent=2))

    if 'dino' in args.methods:
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        from PIL import Image
        processor = AutoProcessor.from_pretrained(DINO_ID, revision=DINO_REVISION)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(DINO_ID, revision=DINO_REVISION).to('cuda').eval()
        prompt = '. '.join(args.targets)+'.'
        report['dino_policy'] = dict(model=DINO_ID, revision=DINO_REVISION, prompt=prompt,
            threshold=.25, text_threshold=.25, source='https://huggingface.co/docs/transformers/en/model_doc/grounding-dino')
        for frame, record in records.items():
            image = Image.open(image_root/'rgb'/(frame+'.png')).convert('RGB')
            inputs = processor(images=image, text=prompt, return_tensors='pt').to('cuda')
            with torch.inference_mode():
                outputs = model(**inputs)
            results = processor.post_process_grounded_object_detection(outputs, inputs.input_ids,
                threshold=.25, text_threshold=.25, target_sizes=[image.size[::-1]])[0]
            detections, unassigned = [], []
            canvas = np.array(image)[:, :, ::-1].copy()
            for box, score, label in zip(results['boxes'], results['scores'], results['text_labels']):
                matches = [n for n in args.targets if n in label]
                if not matches and label.strip() in ['cup', 'extinguisher']:
                    alias = {'cup': 'paper cup', 'extinguisher': 'fire extinguisher'}[label.strip()]
                    matches = [alias] if alias in args.targets else []
                if len(matches) != 1:
                    unassigned.append(dict(raw_label=label, box=box.cpu().tolist(), score=float(score)))
                    continue
                det = dict(name=matches[0], box=box.cpu().tolist(), score=float(score), raw_label=label)
                detections.append(det)
                x0, y0, x1, y1 = map(round, det['box'])
                cv2.rectangle(canvas, (x0, y0), (x1, y1), (0, 255, 0), 2)
                cv2.putText(canvas, f"{det['name']} {det['score']:.2f}", (max(0, x0), max(14, y0-4)),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 0), 1)
            report['frames'][frame]['dino'] = dict(detections=detections, unassigned_detections=unassigned,
                **evaluate_detections(detections, record, args.targets))
            cv2.imwrite(str(out/(frame+'_dino.png')), canvas)
            print('DINO complete '+frame+': '+str(len(detections))+' boxes', flush=True)
        (out/'dino_report.json').write_text(json.dumps(report, indent=2))

    validate_map_snapshot(data, data/'vlmap/vlmaps.h5df', require=True, cfg=cfg)
    after = protected_state(data)
    report['active_maps_unchanged'] = before == after
    report['protected_files'] = before
    (out/'report.json').write_text(json.dumps(report, indent=2))
    if before != after:
        raise RuntimeError('Active map files changed during benchmark')
    print('Saved '+str(out/'report.json'), flush=True)


if __name__ == '__main__':
    main()
