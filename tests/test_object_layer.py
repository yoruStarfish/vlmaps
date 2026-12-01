import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vlmaps.map.object_layer import (LayerBoxes, ObjectLayer, associate, instance_geometry,
                                     judge_tracks, mask_points, match_label)


def det(name, x, frame, score=.6, camera=None):
    return dict(name=name, score=score, frame=frame, center=np.array([x, 0., .8]),
                camera_xy=np.array([frame*.1 if camera is None else camera, 0.]))


def judge(detections, limits=None):
    return judge_tracks(associate(detections, .5), 5, .35, .3, .3, limits or {})


def test_match_label_rejects_merged_phrases():
    classes = ['fire extinguisher', 'bucket', 'bowl']
    assert match_label('extinguisher', classes) == 'fire extinguisher'
    assert match_label('bucket bowl', classes) is None


def test_needs_several_views_from_more_than_one_place():
    few = [det('bowl', 0, f) for f in range(3)]
    still = [det('kettle', 3, f, camera=0.) for f in range(8)]
    good = [det('bucket', 6, f) for f in range(8)]
    reasons = {t['name']: t['rejected'] for t in judge(few+still+good)}
    assert reasons == dict(bowl='too_few_views', kettle='single_viewpoint', bucket=None)


def test_instance_limit_and_class_conflict_keep_strongest_evidence():
    real = [det('microwave', 0, f) for f in range(10)]
    wall = [det('microwave', 4, f) for f in range(6)]
    cup = [det('bowl', .1, f, score=.4) for f in range(6)]
    result = judge(real+wall+cup, dict(microwave=1))
    state = {(t['name'], float(t['center'][0])): t['rejected'] for t in result}
    assert state[('microwave', 0.)] is None
    assert state[('microwave', 4.)] == 'over_instance_limit'
    assert state[('bowl', .1)] == 'weaker_than_microwave'


def test_mask_points_drops_background_depth():
    depth = np.full((40, 40), 1., np.float32)
    depth[:, 30:] = 2.5
    K = np.array([[40., 0, 20], [0, 40., 20], [0, 0, 1]])
    points = mask_points(depth, np.ones((40, 40), bool), K, np.eye(4), .5, 3.)
    assert np.allclose(points[:, 2], 1.)


def write_layer(root, poses='abc', x=1.0, y=-2.0):
    (root/'object_layer').mkdir()
    (root/'poses_source.json').write_text(json.dumps(dict(poses_sha256='abc')))
    item = dict(id='microwave_1', name='microwave', x=x, y=y, z=.8, row=480, col=540, views=6)
    (root/'object_layer/objects.json').write_text(json.dumps(dict(
        signature=dict(poses=poses, classes=['microwave', 'bowl']), objects=[item])))
    np.savez(root/'object_layer/object_masks.npz',
             microwave_1=np.array([[480, 540], [481, 540], [481, 541], [440, 500]]))


def test_query_returns_vlmap_shapes_and_ignores_stray_cell(tmp_path):
    write_layer(tmp_path)
    layer = ObjectLayer.load(tmp_path, 1000, .05)
    contours, centers, boxes = layer.get_pos('Microwave')
    assert isinstance(boxes, LayerBoxes) and len(contours) == 1
    assert contours[0].shape[1] == 2 and len(contours[0]) >= 3
    assert boxes[0] == [479.5, 481.5, 539.5, 541.5]
    assert np.allclose(centers[0], [480.67, 540.33], atol=.01)
    assert layer.get_pos('bowl') is None  # known class, not found: use LSeg


def test_mismatched_poses_or_grid_are_refused(tmp_path):
    write_layer(tmp_path, poses='other')
    with pytest.raises(ValueError):
        ObjectLayer.load(tmp_path, 1000, .05)
    other = tmp_path/'grid'
    other.mkdir()
    write_layer(other)
    with pytest.raises(ValueError):
        ObjectLayer.load(other, 1000, .1)
    assert ObjectLayer.load(tmp_path/'missing', 1000, .05) is None


def test_single_cell_object_still_has_an_area():
    contour, _, box, _ = instance_geometry([[10, 10]])
    assert len(contour) >= 3 and box[1] > box[0] and box[3] > box[2]


def test_outline_with_one_cell_necks_stays_a_valid_polygon():
    from shapely.geometry import Polygon
    cells = [[0, 0], [1, 0], [2, 1], [2, 2], [3, 3], [5, 3], [4, 4]]
    assert Polygon(instance_geometry(cells)[0]).is_valid
