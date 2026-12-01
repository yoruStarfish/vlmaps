"""Read-only decoding of RTAB-Map's saved local occupancy grids."""

import struct
import zlib

import numpy as np


def decode_matrix(blob):
    if not blob:
        return np.empty((0, 0), np.float32), 5
    if len(blob) < 13:
        raise ValueError('Truncated compressed OpenCV matrix')
    rows, cols, kind = struct.unpack('<iii', blob[-12:])
    dtypes = {0: 'u1', 1: 'i1', 2: '<u2', 3: '<i2', 4: '<i4', 5: '<f4', 6: '<f8'}
    depth, channels = kind & 7, (kind >> 3) + 1
    if rows <= 0 or cols <= 0 or depth not in dtypes or not 1 <= channels <= 512:
        raise ValueError('Invalid compressed OpenCV matrix dimensions/type')
    dtype = np.dtype(dtypes[depth])
    raw = zlib.decompress(blob[:-12])
    if len(raw) != rows * cols * channels * dtype.itemsize:
        raise ValueError('Compressed matrix payload size mismatch')
    shape = (rows, cols) if channels == 1 else (rows, cols, channels)
    return np.frombuffer(raw, dtype=dtype).reshape(shape).copy(), kind


def optimized_poses(connection):
    row = connection.execute('SELECT opt_ids,opt_poses FROM Admin LIMIT 1').fetchone()
    if not row or not all(row):
        raise ValueError('Database has no saved optimized poses; export/save optimization first')
    ids, ids_type = decode_matrix(row[0])
    poses, poses_type = decode_matrix(row[1])
    if ids_type != 4 or poses_type != 5 or poses.size != ids.size * 12:
        raise ValueError('Unsupported optimized pose encoding')
    ids, poses = ids.reshape(-1), poses.reshape(-1, 3, 4)
    if len(np.unique(ids)) != len(ids) or not np.isfinite(poses).all():
        raise ValueError('Invalid optimized poses')
    return {int(i): p for i, p in zip(ids, poses) if i > 0}


def grid_parameters(connection):
    row = connection.execute('SELECT parameters FROM Info ORDER BY rowid DESC LIMIT 1').fetchone()
    if not row or not row[0]:
        raise ValueError('Database has no saved parameters')
    params = {}
    for item in row[0].split(';'):
        key, sep, value = item.partition(':')
        if sep and key.startswith(('Grid/', 'GridGlobal/')):
            params[key] = value
    if 'Grid/CellSize' not in params:
        raise ValueError('Grid resolution missing from saved parameters')
    return params


def write_string(stream, value):
    raw = value.encode('utf-8')
    stream.write(struct.pack('<I', len(raw)))
    stream.write(raw)


def write_matrix(stream, blob):
    matrix, kind = decode_matrix(blob)
    rows, cols = matrix.shape[:2]
    raw = matrix.tobytes(order='C')
    stream.write(struct.pack('<iiiQ', rows, cols, kind, len(raw)))
    stream.write(raw)


def write_payload(connection, poses, params, path):
    """Inputs contain local cells and poses only, never Admin.opt_map or a PGM."""
    counts = dict(ground=0, obstacles=0, free=0, nodes=0)
    with path.open('wb') as stream:
        stream.write(b'RGRID01\0')
        stream.write(struct.pack('<I', len(params)))
        for key, value in sorted(params.items()):
            write_string(stream, key)
            write_string(stream, value)
        stream.write(struct.pack('<I', len(poses)))
        for ident, pose in sorted(poses.items()):
            row = connection.execute(
                'SELECT ground_cells,obstacle_cells,empty_cells,cell_size,'
                'view_point_x,view_point_y,view_point_z FROM Data WHERE id=?', (ident,)).fetchone()
            if not row or not row[3] or not any(row[:3]):
                raise ValueError(f'Node {ident} has no saved local grid')
            stream.write(struct.pack('<i', ident))
            stream.write(np.asarray(pose, dtype='<f4').tobytes())
            stream.write(struct.pack('<ffff', row[3], *(float(v or 0) for v in row[4:])))
            for key, blob in zip(['ground', 'obstacles', 'free'], row[:3]):
                matrix, _ = decode_matrix(blob)
                counts[key] += matrix.shape[1]
                write_matrix(stream, blob)
            counts['nodes'] += 1
    return counts
