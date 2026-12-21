"""Add the measured benchmark chart to the verified v2/v3 releases."""
from pathlib import Path
import hashlib,json,shutil,sys
from huggingface_hub import HfApi,CommitOperationAdd
ROOT=Path(__file__).resolve().parents[1]/'hf_release'

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def update(version):
    folder=ROOT/f'word2energy-{version}';rec=json.loads((folder/'PUBLISHED.json').read_text());api=HfApi(token=True)
    if api.whoami()['name']!='nel020513':raise ValueError('Wrong account')
    repo=rec['repo'];info=api.model_info(repo,files_metadata=True)
    if info.sha!=rec['revision']:raise ValueError('Unexpected remote modification')
    for name in ('benchmark.png','benchmark.csv'):shutil.copyfile(ROOT/name,folder/name)
    card=folder/'README.md';content=card.read_text(encoding='utf-8-sig')
    section='## Benchmark comparison\n\n![Historical synonym retrieval benchmark](benchmark.png)\n\n[Numeric values, payload calculations and source notes](benchmark.csv). The horizontal axis is the stored inference weight/vector payload in MiB, including the Qwen AWQ weights and static RRF tail. It is not measured energy or runtime memory. The panel is reused development evidence; training sources and vocabulary coverage differ across models. Google News Word2Vec has 52.7% candidate OOV.\n\n'
    if '## Benchmark comparison' in content:
        start=content.index('## Benchmark comparison');end=content.index('## Usage',start)
        content=content[:start]+section+content[end:]
    else:
        content=content.replace('## Usage\n',section+'## Usage\n',1)
    card.write_text(content,encoding='utf-8',newline='\n')
    files=set(rec['files'])|{'benchmark.png','benchmark.csv'};hashes={name:sha(folder/name) for name in sorted(files-{'SHA256SUMS'})}
    (folder/'SHA256SUMS').write_text(''.join(f'{digest}  {name}\n' for name,digest in hashes.items()),encoding='ascii')
    changed=['README.md','benchmark.png','benchmark.csv','SHA256SUMS']
    commit=api.create_commit(repo_id=repo,repo_type='model',parent_commit=info.sha,commit_message='Add measured comparison chart and benchmark data',operations=[CommitOperationAdd(path_in_repo=n,path_or_fileobj=folder/n) for n in changed])
    remote=api.model_info(repo,revision=commit.oid,files_metadata=True);found={f.rfilename:f for f in remote.siblings if f.rfilename!='.gitattributes'}
    if set(found)!=files:raise ValueError('Unexpected remote file list')
    for n,r in found.items():
        p=folder/n
        if r.size!=p.stat().st_size:raise ValueError(f'Size mismatch: {n}')
        if r.lfs:
            if r.lfs.sha256!=sha(p):raise ValueError(f'Hash mismatch: {n}')
        elif r.blob_id!=hashlib.sha1(f'blob {r.size}\0'.encode()+p.read_bytes()).hexdigest():raise ValueError(f'Blob mismatch: {n}')
    rec.update(revision=commit.oid,files=sorted(files));(folder/'PUBLISHED.json').write_text(json.dumps(rec,indent=2));print('CHART_VERIFIED',repo,commit.oid,flush=True)

if __name__=='__main__':
    for version in sys.argv[1:]:update(version)

