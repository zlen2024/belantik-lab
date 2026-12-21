"""Publish only the checked v1 snapshot to a new private personal model repository."""
from pathlib import Path
import hashlib
import json
import sys

from huggingface_hub import HfApi, ModelCard, get_token

ROOT = Path(__file__).resolve().parent / "word2energy-v1"
FILES = {
    "README.md", "model.safetensors", "config.json", "vocab.json", "pair_graph.json",
    "fixture_14spin.json", "fixture_thrml_result.json", "run_fixture_thrml.py",
    "requirements.txt", "energy_embedding.py", "sampler.py", "w2e.py",
}


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def check_snapshot():
    config = json.loads((ROOT/"config.json").read_text())
    if any(not (ROOT/name).is_file() or (ROOT/name).is_symlink() for name in FILES):
        sys.exit("A required regular file is missing.")
    hashes = {name: digest(ROOT/name) for name in sorted(FILES)}
    if hashes["model.safetensors"] != config["model_sha256"] or hashes["vocab.json"] != config["vocab_sha256"]:
        sys.exit("Weight or vocabulary hash mismatch.")
    if hashes["model.safetensors"] != "f52743c3614f2f8f5ab1d8a4c30b39e2c955b5d59496ccc1a79dbff8f26fa8b2":
        sys.exit("Unexpected v1 checkpoint.")
    manifest = "".join(f"{value}  {name}\n" for name, value in hashes.items())
    if (ROOT/"SHA256SUMS").is_symlink() or (ROOT/"SHA256SUMS").read_text(encoding="ascii") != manifest:
        sys.exit("The release changed since verification. Review it before publishing.")
    card = ModelCard.load(ROOT/"README.md")
    if "thrml" not in card.data.tags:
        sys.exit("Invalid model card.")
    files = sorted(FILES | {"SHA256SUMS"})
    print(f"Verified {len(files)} files, {sum((ROOT/f).stat().st_size for f in files):,} bytes.")
    return files


def main():
    files = check_snapshot()
    if sys.argv[1:] == ["--check"]:
        return
    if len(sys.argv) != 3 or sys.argv[1] != "--publish":
        sys.exit("Use --check or --publish OWNER/word2energy-v1")
    if not get_token():
        sys.exit("Not logged in. Run hf auth login on this machine and retry.")
    api = HfApi(endpoint="https://huggingface.co", token=True)
    name = api.whoami()["name"]
    repo = f"{name}/word2energy-v1"
    if repo != sys.argv[2]:
        sys.exit("Stopped. The destination must match the logged-in personal account and model name.")
    print("Target private model:", repo)
    if not api.repo_exists(repo_id=repo, repo_type="model"):
        api.create_repo(repo_id=repo, repo_type="model", private=True, exist_ok=False)
    info = api.model_info(repo, files_metadata=True)
    if info.private is not True:
        sys.exit("Stopped. The destination is not private.")
    current = {f.rfilename: f for f in info.siblings if f.rfilename != ".gitattributes"}
    if current:
        if set(current) != set(files):
            sys.exit("Stopped. Existing contents differ from the snapshot. Nothing was overwritten.")
        revision = info.sha
    else:
        commit = api.upload_folder(folder_path=ROOT, repo_id=repo, repo_type="model",
                                   allow_patterns=files, parent_commit=info.sha,
                                   commit_message="Word2Energy v1 selector weights, THRML CPU CLI and guide")
        revision = commit.oid
    uploaded = api.model_info(repo, revision=revision, files_metadata=True)
    remote = {f.rfilename: f for f in uploaded.siblings if f.rfilename != ".gitattributes"}
    if uploaded.private is not True or set(remote) != set(files):
        sys.exit("Could not verify private snapshot or file list.")
    for name in files:
        path = ROOT/name
        meta = remote[name]
        if meta.size != path.stat().st_size:
            sys.exit(f"Size mismatch for {name}")
        if meta.lfs is not None:
            if digest(path) != meta.lfs.sha256:
                sys.exit(f"SHA-256 mismatch for {name}")
        else:
            git_blob = hashlib.sha1(f"blob {meta.size}\0".encode()+path.read_bytes()).hexdigest()
            if git_blob != meta.blob_id:
                sys.exit(f"Blob mismatch for {name}")
    print(f"Verified private model https://huggingface.co/{repo}/tree/{revision}")


if __name__ == "__main__":
    main()

