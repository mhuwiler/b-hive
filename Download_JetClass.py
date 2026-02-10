import os
import sys
import tarfile
import urllib.request
from urllib.error import HTTPError, URLError

BASE = "https://zenodo.org/records/6619768/files/JetClass_Pythia_train_100M_part{i}.tar?download=1"
TAR_DIR = "/path/to/folder/jetclass_tars"
OUT_DIR = "/path/to/folder/jetclass_data"
MAX_PARTS = 10

os.makedirs(TAR_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

def head_request(url: str) -> int:
    # Zenodo may redirect; use GET with small range to avoid full download
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status
    except HTTPError as e:
        return e.code
    except URLError:
        return 0  # network error

def download(url: str, dest: str):
    # Support resume
    tmp = dest + ".part"
    mode = "ab" if os.path.exists(tmp) else "wb"
    downloaded = os.path.getsize(tmp) if os.path.exists(tmp) else 0

    headers = {}
    if downloaded > 0:
        headers["Range"] = f"bytes={downloaded}-"

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req) as resp, open(tmp, mode) as f:
        while True:
            chunk = resp.read(1024 * 1024)  # 1 MB
            if not chunk:
                break
            f.write(chunk)

    # Move into final file name
    if os.path.exists(dest):
        os.remove(dest)
    os.replace(tmp, dest)

def extract(tar_path: str, out_dir: str):
    with tarfile.open(tar_path, "r") as tar:
        tar.extractall(path=out_dir)

have_any = False
for i in range(MAX_PARTS):
    url = BASE.format(i=i)
    tar_path = os.path.join(TAR_DIR, f"JetClass_Pythia_train_100M_part{i}.tar")

    code = head_request(url)
    if code != 200:
        if i == 0 and not have_any:
            print(f"No parts found (HTTP {code} on part {i}).")
        else:
            print(f"No more parts (first missing: part {i}, HTTP {code}). Stopping.")
        break

    print(f"Downloading part {i} ...")
    download(url, tar_path)

    print(f"Extracting part {i} ...")
    extract(tar_path, OUT_DIR)

    have_any = True

print(f"Done. TARs in: {TAR_DIR}")
print(f"Extracted data in: {OUT_DIR}")
