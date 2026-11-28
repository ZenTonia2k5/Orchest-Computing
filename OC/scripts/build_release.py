"""
Builds a lightweight OTA release archive (`orchest-v<VERSION>.tar.gz`) and its
`version.json` manifest (with SHA256 checksums) from `OC/`.

Used both by `.github/workflows/release.yml` and for manual release builds.
"""

import argparse
import datetime
import hashlib
import json
import os
import tarfile

OC_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

EXCLUDED_TOP_LEVEL = {
    "models",
    "certs",
    "cluster_nodes_config.json",
    ".env",
    ".pytest_cache",
    "dist",
    "build",
    "__pycache__",
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _should_exclude(rel_path: str) -> bool:
    parts = rel_path.replace("\\", "/").split("/")
    if any(p in EXCLUDED_TOP_LEVEL or p == "__pycache__" or p.startswith(".pytest") for p in parts):
        return True
    if rel_path.endswith((".pyc", ".pyo", ".DS_Store")):
        return True
    return False


def build_release(
    version: str,
    output_dir: str,
    download_base_url: str,
    release_notes: str = "",
) -> dict:
    clean_ver = version.strip().lstrip("v")
    os.makedirs(output_dir, exist_ok=True)
    archive_name = f"orchest-v{clean_ver}.tar.gz"
    archive_path = os.path.join(output_dir, archive_name)

    with tarfile.open(archive_path, "w:gz") as tar:
        for root, dirs, files in os.walk(OC_ROOT):
            rel_root = os.path.relpath(root, OC_ROOT)
            if rel_root == ".":
                rel_root = ""
            dirs[:] = [
                d for d in dirs
                if not _should_exclude(os.path.join(rel_root, d) if rel_root else d)
            ]
            for fname in files:
                rel_file = os.path.join(rel_root, fname) if rel_root else fname
                if _should_exclude(rel_file):
                    continue
                tar.add(os.path.join(root, fname), arcname=rel_file)

    req_path = os.path.join(OC_ROOT, "requirements.txt")
    manifest = {
        "version": clean_ver,
        "download_url": f"{download_base_url.rstrip('/')}/{archive_name}",
        "sha256": sha256_file(archive_path),
        "requirements_sha256": sha256_file(req_path) if os.path.isfile(req_path) else None,
        "release_notes": release_notes or f"Orchest Computing v{clean_ver}",
        "published_at": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    manifest_path = os.path.join(output_dir, "version.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return {"archive_path": archive_path, "manifest_path": manifest_path, "manifest": manifest}


def main():
    parser = argparse.ArgumentParser(description="Build Orchest OTA release tarball and version.json")
    parser.add_argument("--version", required=True, help="Release version (e.g. 1.0.0 or v1.0.0)")
    parser.add_argument("--output-dir", default=os.path.join(OC_ROOT, "dist"), help="Output directory")
    parser.add_argument(
        "--download-base-url",
        default="https://github.com/ZenTonia2k5/Orchest-Computing/releases/latest/download",
        help="Base URL where the archive will be hosted",
    )
    parser.add_argument("--notes", default="", help="Release notes")
    args = parser.parse_args()

    res = build_release(args.version, args.output_dir, args.download_base_url, args.notes)
    print(f"Built archive:  {res['archive_path']}")
    print(f"Built manifest: {res['manifest_path']}")
    print(json.dumps(res["manifest"], indent=2))


if __name__ == "__main__":
    main()

