"""Download the open datasets into data/raw/.   Run:  python -m utils.download_data

TWOSIDES-derived polypharmacy edges (Decagon release) + drug-target edges, both from Stanford BioSNAP.
Dataset pages (verify filenames here if a download 404s):
  https://snap.stanford.edu/biodata/datasets/10017/10017-ChChSe-Decagon.html
  https://snap.stanford.edu/biodata/datasets/10015/10015-ChG-TargetDecagon.html
For the protein-protein layer of the KG, grab the PP-Decagon file from
  https://snap.stanford.edu/biodata/  (PP-Decagon)  and save it as data/raw/ppi.csv.gz  (optional).
"""
import urllib.request
from pathlib import Path

RAW = Path("data/raw")
BASE = "https://snap.stanford.edu/biodata/datasets/{id}/files/{name}"
FILES = [
    ("10017", "ChChSe-Decagon_polypharmacy.csv.gz"),   # ~233 MB: drug pair -> side effect
    ("10015", "ChG-TargetDecagon_targets.csv.gz"),     # drug -> gene targets
]


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for ds_id, name in FILES:
        dest = RAW / name
        if dest.exists():
            print(f"skip {dest}")
            continue
        url = BASE.format(id=ds_id, name=name)
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, dest)
        print(f"  -> {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()