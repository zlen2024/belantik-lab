"""Publish verified, explicitly allowlisted v2/v3 snapshots to the user's Hub."""
from pathlib import Path
import hashlib,json,sys
from huggingface_hub import HfApi
ROOT=Path(__file__).resolve().parents[1]/'hf_release'
OWNER='nel020513'

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def publish(version):
    if version not in ('v2','v3'):raise ValueError('Unexpected version')
    folder=ROOT/f'word2energy-{version}';repo=f'{OWNER}/word2energy-{version}'
    config=json.loads((folder/'config.json').read_text());allowed={'README.md','config.json','vocab.json','graph.json','w2e.py','requirements.txt',*config['checkpoints']}
    hashes={name:sha(folder/name) for name in sorted(allowed)}
    manifest=''.join(f'{digest}  {name}\n' for name,digest in hashes.items())
    if (folder/'SHA256SUMS').read_text()!=manifest:raise ValueError('Local manifest mismatch')
    for name,entry in config['checkpoints'].items():
        if hashes[name]!=entry['sha256']:raise ValueError('Weights mismatch')
    allowed.add('SHA256SUMS');api=HfApi(token=True)
    if api.whoami()['name']!=OWNER:raise ValueError('Wrong authenticated owner')
    if not api.repo_exists(repo,repo_type='model'):api.create_repo(repo,repo_type='model',private=False,exist_ok=False)
    info=api.model_info(repo,files_metadata=True);current={f.rfilename:f for f in info.siblings if f.rfilename!='.gitattributes'}
    if info.private:raise ValueError('Unexpected private repository')
    if current and set(current)!=allowed:raise ValueError('Unexpected existing contents; refusing overwrite')
    if not current:
        print('UPLOAD',repo,flush=True)
        commit=api.upload_folder(repo_id=repo,repo_type='model',folder_path=folder,allow_patterns=sorted(allowed),parent_commit=info.sha,commit_message=f'Word2Energy {version}: verified Ising checkpoints and standalone runtime')
        revision=commit.oid
    else:revision=info.sha
    info=api.model_info(repo,revision=revision,files_metadata=True);remote={f.rfilename:f for f in info.siblings if f.rfilename!='.gitattributes'}
    if info.private or set(remote)!=allowed:raise ValueError('Remote file list mismatch')
    for name in sorted(allowed):
        path=folder/name;r=remote[name]
        if r.size!=path.stat().st_size:raise ValueError(f'File size mismatch: {name}')
        if r.lfs is not None:
            if r.lfs.sha256!=sha(path):raise ValueError(f'LFS hash mismatch: {name}')
        else:
            blob=hashlib.sha1(f'blob {r.size}\0'.encode()+path.read_bytes()).hexdigest()
            if r.blob_id!=blob:raise ValueError(f'Blob hash mismatch: {name}')
    record={'repo':repo,'revision':revision,'url':f'https://huggingface.co/{repo}','verification':'all files, sizes and hashes verified','files':sorted(allowed)}
    (folder/'PUBLISHED.json').write_text(json.dumps(record,indent=2));print('PUBLISHED',json.dumps(record),flush=True)

if __name__=='__main__':
    for version in sys.argv[1:]:publish(version)
