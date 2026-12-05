"""Prepare one collection folder from its own saved RTAB-Map database."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from vlmaps.utils.pose_snapshot import graph_snapshot, image_manifest


def database_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def export_session(session, database=None, depth_scale=1.0):
    """Export only final graph nodes; never reuse unrelated loose image files.

    depth_scale multiplies every exported depth (camera depth-scale correction);
    it is recorded in rgbd_source.json, so a session cannot mix two scales.
    """
    if not (np.isfinite(depth_scale) and 0.5 < depth_scale < 2.0):
        raise ValueError(f'深度倍率不合理：{depth_scale}')
    session = Path(session).resolve()
    target = session / 'rtabmap.db'
    database = Path(database).resolve() if database else target.resolve()
    if not database.is_file():
        raise ValueError(f'找不到資料庫：{database}；請放入本次資料夾的 rtabmap.db，或用 --database 指定')
    session.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.resolve() != database:
        raise ValueError('本次資料夾已有另一份 rtabmap.db，請使用新資料夾')
    if not target.exists():
        target.symlink_to(database)
    poses, graph_hash = graph_snapshot(database)
    if not poses:
        raise ValueError('資料庫沒有最終優化節點')
    fingerprint = database_hash(database)
    manifest = session / 'rgbd_source.json'
    if manifest.exists():
        info = json.loads(manifest.read_text())
        if (info['database_sha256'] != fingerprint or info['graph_sha256'] != graph_hash
                or info['image_files'] != image_manifest(session)):
            raise ValueError('資料庫或 RGB-D 已變更，請使用新的收集資料夾')
        if info.get('depth_scale', 1.0) != depth_scale:
            raise ValueError(f'本資料夾深度倍率是 {info.get("depth_scale", 1.0)}，'
                             f'與這次的 {depth_scale} 不同，請使用新的收集資料夾')
        return info
    if any((session / kind).exists() for kind in ('rgb', 'depth')):
        raise ValueError('已有未驗證來源的 rgb/depth，請使用新資料夾；程式不會混用或覆寫')

    root = Path(__file__).resolve().parents[3]
    source = root / 'vlmapsSrc/tools/rtabmap_rgbd_export'
    build = root / 'temp/rtabmap_rgbd_export/build'
    build.mkdir(parents=True, exist_ok=True)
    print('準備 RGB-D 解碼工具（使用本機 RTAB-Map）…', flush=True)
    with (build / 'build.log').open('w') as log:
        for cmd in (
            ['cmake', '-S', str(source), '-B', str(build), '-DCMAKE_BUILD_TYPE=Release',
             '-DCMAKE_PREFIX_PATH=/opt/ros/' + os.environ.get('ROS_DISTRO', 'humble')],
            ['cmake', '--build', str(build), '--target', 'rtabmap_rgbd_export', '--parallel', '2'],
        ):
            if subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode:
                raise RuntimeError(f'RGB-D 工具編譯失敗：{build / "build.log"}')
    # Incomplete exports stay temporary and cannot masquerade as complete input.
    with tempfile.TemporaryDirectory(prefix='.rgbd_export_', dir=session) as temporary:
        staging = Path(temporary)
        for kind in ('rgb', 'depth'):
            (staging / kind).mkdir()
        ids = staging / 'ids.txt'
        ids.write_text(''.join(f'{node}\n' for node in sorted(poses)))
        subprocess.run([str(build / 'rtabmap_rgbd_export'), str(database), str(ids), str(staging)], check=True)
        if database_hash(database) != fingerprint:
            raise ValueError('資料庫在匯出途中被修改，請先正常停止 SLAM 再重試')
        if depth_scale != 1.0:
            print(f'深度乘上倍率 {depth_scale}', flush=True)
            for path in (staging / 'depth').glob('*.npy'):
                np.save(path, (np.load(path) * depth_scale).astype(np.float32))
        for kind in ('rgb', 'depth'):
            (staging / kind).rename(session / kind)
    info = dict(database_sha256=fingerprint, graph_sha256=graph_hash,
                node_ids=sorted(poses), image_files=image_manifest(session), depth_scale=depth_scale)
    manifest.write_text(json.dumps(info, indent=2))
    return info
