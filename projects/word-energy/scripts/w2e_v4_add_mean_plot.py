"""Add the nine-benchmark mean plot to the published v4 card. `--publish` uploads and verifies."""
import hashlib, json, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'hf_release/word2energy-v4'
SRC = ROOT / 'experiments/w2e/mean_plot'
REPO = 'nel020513/word2energy-v4'
NEW = {'mean9.png': SRC / 'mean9_draft.png', 'mean9.csv': SRC / 'mean9.csv'}
CHANGED = ['README.md', 'SHA256SUMS', 'mean9.csv', 'mean9.png']


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def build():
    card = OUT / 'README.md'
    text = card.read_text(encoding='utf-8')
    if 'mean9.png' in text or text.count('## Other sets') != 1:
        raise SystemExit('Card is not in the expected state')
    for name, src in NEW.items():
        shutil.copyfile(src, OUT / name)
    section = ('## Mean word-similarity score against model size\n\n'
               '![Mean of nine similarity benchmarks against inference weight payload](mean9.png)\n\n'
               '[Per-benchmark values and means](mean9.csv). The score is the unweighted mean of the nine sets above, '
               'which had been seen before these checkpoints were built (exploratory). The default checkpoint is '
               '1.25 points above Google News cosine and contains Google News information itself. The Gaussian line takes '
               'the best paper variant separately on each benchmark, so it is not a single model. The vertical axis starts at 40.\n\n')
    card.write_text(text.replace('## Other sets', section + '## Other sets'), encoding='utf-8', newline='\n')
    names = sorted({line.split('  ')[1] for line in (OUT / 'SHA256SUMS').read_text().splitlines()} | set(NEW))
    (OUT / 'SHA256SUMS').write_text(''.join(f'{sha(OUT / n)}  {n}\n' for n in names), encoding='ascii', newline='\n')
    print('BUILT')


def publish():
    from huggingface_hub import CommitOperationAdd, HfApi
    for line in (OUT / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ')
        if sha(OUT / name) != digest:
            raise ValueError(f'manifest mismatch: {name}')
    record = json.loads((OUT / 'PUBLISHED.json').read_text())
    api = HfApi(token=True)
    if api.whoami()['name'] != 'nel020513' or api.model_info(REPO).sha != record['revision']:
        raise ValueError('Wrong account or unexpected remote modification')
    commit = api.create_commit(
        repo_id=REPO, parent_commit=record['revision'], commit_message='v4 card: add mean-of-nine benchmark plot',
        operations=[CommitOperationAdd(path_in_repo=n, path_or_fileobj=OUT / n) for n in CHANGED])
    remote = {f.rfilename: f for f in api.model_info(REPO, revision=commit.oid, files_metadata=True).siblings
              if f.rfilename != '.gitattributes'}
    files = sorted(set(record['files']) | set(NEW))
    if sorted(remote) != files:
        raise ValueError('Remote file list mismatch')
    for name, r in remote.items():
        p = OUT / name
        ok = r.lfs.sha256 == sha(p) if r.lfs else r.blob_id == hashlib.sha1(f'blob {r.size}\0'.encode() + p.read_bytes()).hexdigest()
        if r.size != p.stat().st_size or not ok:
            raise ValueError(f'mismatch: {name}')
    record.update(previous_revision=record['revision'], revision=commit.oid, files=files)
    (OUT / 'PUBLISHED.json').write_text(json.dumps(record, indent=2))
    print('PUBLISHED', commit.oid)


if __name__ == '__main__':
    publish() if '--publish' in sys.argv else build()
