"""Teacher-free joint-energy scoring and 149-spin Ising programs for D1."""
from pathlib import Path
import json
import numpy as np


class JointEmbedding:
    def __init__(self, checkpoint, vocabulary, graph):
        with np.load(checkpoint, allow_pickle=False) as archive:
            self.fields = archive['fields']
        self.vocab = json.loads(Path(vocabulary).read_text(encoding='utf-8'))
        self.index = {word: i for i, word in enumerate(self.vocab)}
        self.graph = json.loads(Path(graph).read_text(encoding='utf-8'))
        if self.fields.shape != (len(self.vocab), 275):
            raise ValueError('Invalid embedding shape')
        if not np.isfinite(self.fields).all():
            raise ValueError('Nonfinite parameters')

    @staticmethod
    def log_partition(rows):
        rows = np.asarray(rows, dtype=np.float64)
        leaves = rows[..., :126].reshape(rows.shape[:-1] + (21, 6))
        couplings = rows[..., 128:254].reshape(leaves.shape)
        selectors = rows[..., 254:]
        positive = leaves + couplings
        negative = leaves - couplings
        z = np.logaddexp(selectors + np.logaddexp(positive, -positive).sum(axis=-1),
                        -selectors + np.logaddexp(negative, -negative).sum(axis=-1))
        free = rows[..., 126:128]
        return z.sum(axis=-1) + np.logaddexp(free, -free).sum(axis=-1)

    def similarity(self, left, right):
        a = self.fields[self.index[left]].astype(np.float64)
        b = self.fields[self.index[right]].astype(np.float64)
        return float(self.log_partition((a+b)*.5) - .5*(self.log_partition(a)+self.log_partition(b)))

    def nearest(self, word, top_k=10, chunk_size=4096):
        if not 1 <= top_k < len(self.vocab):
            raise ValueError('Invalid top_k')
        i = self.index[word]
        a = self.fields[i].astype(np.float64)
        scores = np.empty(len(self.vocab), dtype=np.float64)
        a_z = self.log_partition(a)
        for start in range(0, len(scores), chunk_size):
            stop = min(start+chunk_size, len(scores))
            b = self.fields[start:stop].astype(np.float64)
            scores[start:stop] = self.log_partition((a+b)*.5)-.5*(a_z+self.log_partition(b))
        scores[i] = -np.inf
        ids = np.lexsort((np.arange(len(scores)), -scores))[:top_k]
        return [(self.vocab[j], float(scores[j])) for j in ids]

    def program(self, left, right=None):
        """One word or the midpoint Ising program for joint readout."""
        row = self.fields[self.index[left]].astype(np.float64)
        if right is not None:
            row = (row + self.fields[self.index[right]])*.5
        return {'bias': np.r_[row[:128], row[254:]], 'weights': row[128:254],
                'edges': np.asarray(self.graph['edges'], dtype=np.int32),
                'coordinates': np.asarray(self.graph['coordinates']),
                'color': np.asarray(self.graph['color']), 'beta': 1.0}
