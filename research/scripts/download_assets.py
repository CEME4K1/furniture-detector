"""Download the two public original assets; preserve already downloaded files."""
from pathlib import Path
import hashlib
import urllib.request
import zipfile
ROOT = Path(__file__).resolve().parents[1]
ASSETS = [
    ("https://github.com/ultralytics/assets/releases/download/v0.0.0/homeobjects-3K.zip", "data/downloads/homeobjects-3K.zip", "2ea51e983145a5c2329a8a48155103c80aded7efff017e7781c4741d54569b0b"),
    ("https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt", "models/pretrained/yolo11n.pt", "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"),
]

def main():
    for url,relative,expected in ASSETS:
        destination = ROOT/relative
        destination.parent.mkdir(parents=True,exist_ok=True)
        if not destination.exists():
            partial = destination.with_suffix(destination.suffix+".part")
            print(f"Downloading {url}",flush=True)
            with urllib.request.urlopen(url,timeout=120) as response, partial.open("wb") as output:
                while chunk:=response.read(1024*1024):
                    output.write(chunk)
            partial.replace(destination)
        checksum = hashlib.sha256(destination.read_bytes()).hexdigest()
        if expected and checksum != expected:
            raise RuntimeError(f"Checksum mismatch: {destination}. Source may have changed; use a new dataset version.")
        if destination.suffix==".zip":
            with zipfile.ZipFile(destination) as archive:
                if archive.testzip() is not None:
                    raise RuntimeError("Archive is corrupt")
        print(f"Verified {relative}: SHA256 {checksum}",flush=True)

if __name__=="__main__":
    main()
