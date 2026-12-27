"""Upload hf_release/word2energy to a NEW Hugging Face repo and compare every remote file with the local one.
python hf_release/publish_word2energy.py OWNER/word2energy   (private; making it public is a separate, explicit step)"""
import hashlib, json, sys
from pathlib import Path
from huggingface_hub import HfApi
O = Path(__file__).resolve().parent / "word2energy"; repo = sys.argv[1]; api = HfApi()
sums = dict(reversed(l.split("  ")) for l in (O / "SHA256SUMS").read_text().splitlines()); files = sorted([*sums, "SHA256SUMS"])
assert all(hashlib.sha256((O / f).read_bytes()).hexdigest() == h for f, h in sums.items()), "changed since the build"
assert api.whoami()["name"] == repo.split("/")[0] and not api.repo_exists(repo), "wrong account, or the repo exists"
api.create_repo(repo, private=True, exist_ok=False)
sha = api.upload_folder(repo_id=repo, folder_path=O, allow_patterns=files, commit_message="Word2Energy: 5,000 words trained from spin samples").oid
i = api.model_info(repo, revision=sha, files_metadata=True); remote = {s.rfilename: s for s in i.siblings if s.rfilename != ".gitattributes"}; assert set(remote) == set(files), set(remote) ^ set(files)
for f, s in remote.items():
    b = (O / f).read_bytes(); assert s.size == len(b) and ((s.lfs.sha256 == hashlib.sha256(b).hexdigest()) if s.lfs else s.blob_id == hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()), f
(O / "PUBLISHED.json").write_text(json.dumps(dict(repo=repo, revision=sha, url=f"https://huggingface.co/{repo}", private=i.private, files=files, verification="all files, sizes and hashes verified"), indent=1)); print("verified", repo, sha, "private" if i.private else "public")
