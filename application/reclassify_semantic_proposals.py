"""Exploratory CLIP verification of automatic detector proposals.

No evaluation box enters proposal generation or classification. Uses both
assigned and ambiguous DINO boxes, class-agnostic NMS, and explicit distractors.
This is a development-set experiment, not an independent test-set result.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import torch
import clip

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from application.benchmark_semantic_methods import TARGETS, box_iou, evaluate_detections, protected_state


def unique_proposals(detections, threshold=.7):
    kept = []
    for item in sorted(detections, key=lambda d: -d['score']):
        if all(box_iou(item['box'], p['box']) < threshold for p in kept):
            kept.append(item)
    return kept


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=REPO.parent/'dataset_optimized')
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--benchmark', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data, out = args.data.resolve(), args.output.resolve()
    if out == data or data in out.parents:
        raise ValueError('Write verification output outside active dataset')
    out.mkdir(parents=True, exist_ok=True)
    before = protected_state(data)
    annotations = json.loads(args.annotations.read_text())['frames']
    benchmark = json.loads(args.benchmark.read_text())
    names = TARGETS+['floor', 'wall', 'table', 'rice cooker', 'kettle', 'plant', 'sandwich',
        'microwave', 'bottle', 'water pitcher', 'chair', 'door', 'sign', 'cardboard box', 'background']
    templates = ['a photo of a {}.', 'a picture of a {}.', 'a printed picture of a {}.']
    model, preprocess = clip.load('ViT-B/32', device='cuda')
    with torch.inference_mode():
        text = model.encode_text(clip.tokenize([t.format(n) for n in names for t in templates]).to('cuda')).float()
        text = torch.nn.functional.normalize(text, dim=-1).reshape(len(names), len(templates), -1).mean(1)
        text = torch.nn.functional.normalize(text, dim=-1)
    report = dict(policy=dict(model='ViT-B/32', names=names, templates=templates,
        nms_iou=.7, crop_padding_fraction=.1, optional_cosine_margin=.02,
        source='https://github.com/openai/CLIP'), inference_uses_annotations=False,
        limitations=['Exploratory policy selected after observing baseline errors; requires held-out validation.',
            'CLIP rankings and cosine margins are not calibrated detection probabilities.',
            'Proposals are detector boxes, not pixel segmentation masks.'], frames={})
    for frame, annotation in annotations.items():
        image = Image.open(data/'rgb'/(frame+'.png')).convert('RGB')
        dino = benchmark['frames'][frame]['dino']
        proposals = unique_proposals(dino['detections']+dino.get('unassigned_detections', []))
        classified, kept, gated = [], [], []
        for proposal in proposals:
            x0, y0, x1, y1 = proposal['box']
            dx, dy = (x1-x0)*.1, (y1-y0)*.1
            crop = [max(0, int(x0-dx)), max(0, int(y0-dy)), min(image.width, int(np.ceil(x1+dx))),
                    min(image.height, int(np.ceil(y1+dy)))]
            if crop[0] >= crop[2] or crop[1] >= crop[3]:
                continue
            with torch.inference_mode():
                feat = model.encode_image(preprocess(image.crop(crop)).unsqueeze(0).to('cuda')).float()
                feat = torch.nn.functional.normalize(feat, dim=-1)
                scores = (feat @ text.T)[0].cpu().numpy()
            order = np.argsort(scores)[::-1]
            top, second = order[:2]
            record = dict(name=names[top], box=proposal['box'], score=float(scores[top]),
                cosine_margin=float(scores[top]-scores[second]), source_proposal=proposal,
                crop=crop, ranking=[dict(name=names[i], cosine=float(scores[i])) for i in order[:5]])
            classified.append(record)
            if names[top] in TARGETS:
                kept.append(record)
                if record['cosine_margin'] >= .02:
                    gated.append(record)
        report['frames'][frame] = dict(classified_proposals=classified,
            dino=dict(detections=kept, **evaluate_detections(kept, annotation)),
            margin_gated=dict(detections=gated, **evaluate_detections(gated, annotation)))
        canvas = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        for item in classified:
            x0, y0, x1, y1 = map(round, item['box'])
            color = (0, 255, 0) if item in gated else (0, 165, 255)
            cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 2)
            cv2.putText(canvas, f"{item['name']} d={item['cosine_margin']:.3f}",
                (max(0, x0), max(14, y0-4)), cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1)
        cv2.imwrite(str(out/(frame+'_verified.png')), canvas)
        print(frame+': '+str([(r['name'], round(r['cosine_margin'], 3)) for r in classified]), flush=True)
    report['active_maps_unchanged'] = before == protected_state(data)
    (out/'report.json').write_text(json.dumps(report, indent=2))
    if not report['active_maps_unchanged']:
        raise RuntimeError('Active map files changed during verification')


if __name__ == '__main__':
    main()
