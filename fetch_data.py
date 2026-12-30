"""Fetch the pinned official LeRobot dataset's numeric Parquet and metadata (no video)."""
from pathlib import Path
import hashlib, json, urllib.request
REPO = "lerobot/svla_so101_pickplace"
REVISION = "f641879e22172be7e8161d5e6c1503c2d2feb657"
FILES = ["meta/info.json", "data/chunk-000/file-000.parquet"]
ROOT = Path("data/raw")
def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in FILES:
        path = ROOT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}"
        if not path.exists():
            tmp = path.with_suffix(path.suffix + ".part")
            print("Fetching", url, flush=True)
            with urllib.request.urlopen(url, timeout=90) as response, tmp.open("wb") as f:
                while chunk := response.read(1024*1024): f.write(chunk)
            tmp.replace(path)
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {"repo": REPO, "revision": REVISION, "files": hashes,
                "license": "Apache-2.0", "source": f"https://huggingface.co/datasets/{REPO}"}
    (ROOT / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
if __name__ == "__main__": main()
