"""Length-prefixed frame protocol shared by the env-side and policy-side processes.

Only stdlib + basic numpy: must import under numpy 1.26 (py310) and 2.2 (py312).
"""
import json
import struct

import numpy as np

MAX_FRAME = 64 * 1024 * 1024
_HEADER_LEN = struct.Struct('>I')
_FRAME_LEN = struct.Struct('>Q')


def recv_exact(sock, count):
    buffer = bytearray()
    while len(buffer) < count:
        chunk = sock.recv(count - len(buffer))
        if not chunk:
            raise ConnectionError(f'Peer closed after {len(buffer)}/{count} bytes')
        buffer.extend(chunk)
    return bytes(buffer)


def send_frame(sock, header, blobs=()):
    blobs = [bytes(b) for b in blobs]
    payload = dict(header)
    payload['blob_sizes'] = [len(b) for b in blobs]
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False).encode('utf-8')
    body = _HEADER_LEN.pack(len(encoded)) + encoded + b''.join(blobs)
    if len(body) > MAX_FRAME:
        raise ValueError(f'Frame too large: {len(body)}')
    sock.sendall(_FRAME_LEN.pack(len(body)) + body)


def recv_frame(sock):
    (total,) = _FRAME_LEN.unpack(recv_exact(sock, _FRAME_LEN.size))
    if not _HEADER_LEN.size <= total <= MAX_FRAME:
        raise ValueError(f'Bad frame length: {total}')
    body = recv_exact(sock, total)
    (header_len,) = _HEADER_LEN.unpack(body[:_HEADER_LEN.size])
    start = _HEADER_LEN.size
    header = json.loads(body[start:start + header_len].decode('utf-8'))
    offset = start + header_len
    blobs = []
    for size in header['blob_sizes']:
        if size < 0 or offset + size > len(body):
            raise ValueError('Blob length exceeds frame body')
        blobs.append(body[offset:offset + size])
        offset += size
    if offset != len(body):
        raise ValueError('Trailing bytes after declared blobs')
    return header, blobs


def pack_rgb(image):
    array = np.ascontiguousarray(image, dtype=np.uint8)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f'RGB must be HxWx3, got {array.shape}')
    return array.tobytes(), list(array.shape)


def unpack_rgb(blob, shape):
    array = np.frombuffer(blob, dtype=np.uint8)
    if array.size != int(np.prod(shape)):
        raise ValueError(f'RGB blob size {array.size} != shape {shape}')
    return array.reshape(tuple(shape)).copy()


def pack_f32(array):
    array = np.ascontiguousarray(array, dtype=np.float32)
    return array.tobytes(), list(array.shape)


def unpack_f32(blob, shape):
    array = np.frombuffer(blob, dtype=np.float32)
    if array.size != int(np.prod(shape)):
        raise ValueError(f'float32 blob size {array.size} != shape {shape}')
    return array.reshape(tuple(shape)).copy()