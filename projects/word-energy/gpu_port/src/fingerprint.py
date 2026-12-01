"""Backend-neutral output fingerprints (no JAX platform side effects; safe to import inside a GPU sandbox)."""
import hashlib
import json
import struct
import numpy as np


def output_hashes(output):
    """Fingerprint exact bytes and array metadata of (cold_h, logical_spins, swap_rates, cf_rate) for offline comparison."""
    hashes = {}
    for name, value in zip(('cold_h', 'logical_spins'), output[:2]):
        arr = np.asarray(value)
        header = json.dumps({'shape': arr.shape, 'dtype': arr.dtype.str}, sort_keys=True).encode('ascii')
        hashes[name] = hashlib.sha256(header + b'\0' + arr.tobytes()).hexdigest()
    rates = list(output[2]) + ([] if output[3] is None else [output[3]])
    data = b''.join(struct.pack('!d', float(v)) for v in rates)
    data += b'\x01' if output[3] is None else b'\x00'
    hashes['acceptance_rates'] = hashlib.sha256(data).hexdigest()
    return hashes
