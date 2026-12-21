"""Content-addressed publication fixture; not a durable research artifact store."""
import hashlib
import json
import os
from pathlib import Path
import re

_RUN = re.compile(r'^[a-f0-9]{32}$')
_SHA = re.compile(r'^[a-f0-9]{64}$')


def _encode(payload):
    def check(value):
        if type(value) is dict:
            if any(type(key) is not str for key in value):
                raise ValueError('JSON object keys must be strings')
            for child in value.values():
                check(child)
        elif type(value) is list:
            for child in value:
                check(child)
        elif type(value) not in (str, bool, int, float, type(None)):
            raise ValueError('unsupported JSON value')
    check(payload)
    return json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def _strict_decode(data):
    def reject_constant(value):
        raise ValueError('nonfinite JSON number')
    value = json.loads(data, parse_constant=reject_constant)
    if _encode(value) != data:
        raise ValueError('noncanonical JSON')
    return value


def _create(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(data); stream.flush(); os.fsync(stream.fileno())


def prepare(root, payload):
    """Write immutable bytes first; an absent marker means incomplete."""
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    data = _encode(payload); _strict_decode(data)
    digest = hashlib.sha256(data).hexdigest()
    path = root / (digest + '.blob')
    try:
        _create(path, data)
    except FileExistsError:
        if path.read_bytes() != data:
            raise ValueError('blob content mismatch')
    return digest


def publish(root, run_id, digest):
    """Publish exactly once after verifying the complete immutable blob."""
    if not isinstance(run_id, str) or not _RUN.fullmatch(run_id) or not isinstance(digest, str) or not _SHA.fullmatch(digest):
        raise ValueError('invalid identity')
    root = Path(root); data = (root / (digest + '.blob')).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('blob hash mismatch')
    _strict_decode(data)
    _create(root / (run_id + '.marker'), _encode({'run_id': run_id, 'blob_sha256': digest}))


def read_published(root, run_id, *, expected_digest):
    """Fail closed on missing, malformed or mismatched marker/blob."""
    if not isinstance(run_id, str) or not _RUN.fullmatch(run_id) or not isinstance(expected_digest, str) or not _SHA.fullmatch(expected_digest):
        raise ValueError('invalid identity')
    root = Path(root)
    marker = _strict_decode((root / (run_id + '.marker')).read_bytes())
    if not isinstance(marker, dict) or set(marker) != {'run_id', 'blob_sha256'} or marker['run_id'] != run_id or not isinstance(marker['blob_sha256'], str) or not _SHA.fullmatch(marker['blob_sha256']):
        raise ValueError('invalid marker')
    if marker['blob_sha256'] != expected_digest:
        raise ValueError('marker differs from independently trusted digest')
    data = (root / (marker['blob_sha256'] + '.blob')).read_bytes()
    if hashlib.sha256(data).hexdigest() != marker['blob_sha256']:
        raise ValueError('blob hash mismatch')
    return _strict_decode(data)
