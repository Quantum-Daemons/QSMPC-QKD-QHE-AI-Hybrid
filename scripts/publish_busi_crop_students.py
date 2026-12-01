#!/usr/bin/env python3
"""Stage the two BUSI-crop students on the Hugging Face Hub, privately (Round 86, batch 14; the owner's choice of
2026-11-29: private until the owner approves public). There is no public option: BUSI's authors publish no licence, and
making a repository public is the owner's decision, taken on the Hub, not here.

Creates each private repository if absent, refuses to upload to one that is not private, uploads the card, weights,
manifest, export report and graphs (never fixtures), verifies every staged file against the local one by hash, and
writes `models/busi_crop_students_hub.json` with each repository's revision and the files' SHA-256.

    python scripts/publish_busi_crop_students.py            # stage privately
    python scripts/publish_busi_crop_students.py --dry-run  # list what would be staged
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from qsh.models import registry  # noqa: E402

HUB = REPO / "models" / "busi_crop_students_hub.json"
FILES = ("README.md", "weights.json", "manifest.json", "export_report.json", "onnx/model.onnx", "onnx/model_int8.onnx")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\x00" % len(data) + data).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    E = _load("export_busi_crop_students", REPO / "scripts" / "export_busi_crop_students.py")
    rec = json.loads(E.RECORD.read_text())
    for key, out in E.OUT.items():                          # the gates first: a card and its metrics are the record's
        if (out / "README.md").read_text() != E.card(key, rec):
            raise SystemExit(f"{out.name}/README.md is not the record's card: stage nothing")
        if not E.local(key, "weights.json").exists():
            raise SystemExit(f"{E.local(key, 'weights.json')} is not on this machine: stage nothing")
        if json.loads(E.local(key, "weights.json").read_text()).get("metrics") != E.metrics(key, rec):
            raise SystemExit(f"{out.name}/weights.json's metrics are not the record's: stage nothing")
    staged = {k: [f for f in FILES if E.local(k, f).exists()] for k in E.OUT}
    if args.dry_run:
        print(json.dumps({f"{registry.HF_NAMESPACE}/{E.HUB[k]}": v for k, v in staged.items()}, indent=1))
        return 0
    from huggingface_hub import HfApi

    P = _load("publish_hf", REPO / "scripts" / "publish_hf.py")
    api = HfApi(token=P.token())
    hub = {}
    for key, out in E.OUT.items():
        repo_id = f"{registry.HF_NAMESPACE}/{E.HUB[key]}"
        api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
        if not api.repo_info(repo_id).private:
            raise SystemExit(f"{repo_id} is not private: stage nothing")
        with tempfile.TemporaryDirectory() as td:  # the Hub folder's layout, the weights copied from private/
            for f in staged[key]:
                (Path(td) / f).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(E.local(key, f), Path(td) / f)
            commit = api.upload_folder(folder_path=td, repo_id=repo_id, allow_patterns=list(staged[key]),
                                       commit_message="Stage the BUSI lesion-crop student privately, with its card")
        revision = commit.oid
        info = {i.path: i for i in api.get_paths_info(repo_id, list(staged[key]), revision=revision, expand=True)}
        files = {}
        for f in staged[key]:
            data = E.local(key, f).read_bytes()
            remote = info.get(f)
            if remote is None:
                raise SystemExit(f"{repo_id}: {f} is not in the staged revision")
            lfs = getattr(remote, "lfs", None)
            ok = (lfs.sha256 == hashlib.sha256(data).hexdigest()) if lfs else (remote.blob_id == git_blob_sha1(data))
            if not ok:
                raise SystemExit(f"{repo_id}: the staged {f} is not the local file")
            files[f] = hashlib.sha256(data).hexdigest()
        hub[key] = {"repo": repo_id, "revision": revision, "private": True, "files": files}
        print(f"{repo_id}: staged privately at {revision[:12]}, {len(files)} files verified")
    HUB.write_text(json.dumps(hub, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
