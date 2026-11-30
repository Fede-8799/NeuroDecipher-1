"""Read a pinned, trusted Actions snapshot on a CPU without installing PyTorch.

Only named arrays used for inspection. No checkpoint rewrite, training or solver.
"""
import codecs
from collections import OrderedDict
import hashlib
import io
import json
import pickle
from zipfile import ZipFile

import numpy as np


def restore_tensor(storage, offset, shape, stride, *_):
    return np.ndarray(shape, dtype=storage.dtype, buffer=storage, offset=offset*storage.itemsize,
                      strides=tuple(x*storage.itemsize for x in stride))


class ArrayReader(pickle.Unpickler):
    symbols = {
        ('torch._utils', '_rebuild_tensor_v2'): restore_tensor,
        ('torch', 'FloatStorage'): np.dtype('<f4'),
        ('torch', 'ByteStorage'): np.dtype('u1'),
        ('collections', 'OrderedDict'): OrderedDict,
        ('numpy.core.multiarray', '_reconstruct'): np.core.multiarray._reconstruct,
        ('numpy', 'ndarray'): np.ndarray,
        ('numpy', 'dtype'): np.dtype,
        ('_codecs', 'encode'): codecs.encode,
    }

    def __init__(self, archive):
        self.archive = archive
        path = next(p for p in archive.namelist() if p.endswith('/data.pkl'))
        self.prefix = path.rsplit('/', 1)[0]
        super().__init__(io.BytesIO(archive.read(path)))

    def find_class(self, module, name):
        return self.symbols[(module, name)]

    def persistent_load(self, key):
        kind, dtype, name, location, count = key
        assert kind == 'storage' and location == 'cpu'
        data = self.archive.read(self.prefix + '/data/' + name)
        assert len(data) == count*dtype.itemsize
        return np.frombuffer(data, dtype)


def read(path):
    with ZipFile(path) as bundle:
        sha = dict(line.split()[::-1] for line in bundle.read('CHECKPOINT.sha256').decode().splitlines())
        cfg = bundle.read('config.json')
        weights = bundle.read('resume.pt')
        for filename, raw in [('config.json', cfg), ('resume.pt', weights)]:
            assert hashlib.sha256(raw).hexdigest() == sha[filename]
        cfg = json.loads(cfg)
        with ZipFile(io.BytesIO(weights)) as archive:
            state = ArrayReader(archive).load()
        fingerprint = hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
        assert state['fingerprint'] == fingerprint
        return cfg, state, sha
