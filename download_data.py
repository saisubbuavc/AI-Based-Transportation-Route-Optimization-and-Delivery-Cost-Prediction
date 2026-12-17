from pathlib import Path
import requests, zipfile, io, tarfile

RECORD_ID = "15310106"
RAW_DIR = Path(__file__).parent / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

def download_dataset():
    api = f"https://zenodo.org/api/records/{RECORD_ID}"
    response = requests.get(api, timeout=60)
    response.raise_for_status()
    record = response.json()
    files = record.get("files", [])
    if not files:
        raise RuntimeError("Zenodo returned no downloadable files. Open https://zenodo.org/records/15310106 and download the files manually into data/raw/.")
    for item in files:
        key = item["key"]
        target = RAW_DIR / key
        if target.exists() and target.stat().st_size > 0:
            print(f"Already downloaded: {key}")
            continue
        url = item.get("links", {}).get("self")
        if not url:
            continue
        print(f"Downloading {key} ...")
        with requests.get(url, stream=True, timeout=180) as r:
            r.raise_for_status()
            with open(target, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024*1024):
                    if chunk:
                        f.write(chunk)
        if target.suffix.lower() == ".zip":
            with zipfile.ZipFile(target) as z:
                z.extractall(RAW_DIR)
        elif target.suffix.lower() in (".tar", ".gz", ".tgz"):
            with tarfile.open(target) as t:
                t.extractall(RAW_DIR)
    print("Download/extraction finished:", RAW_DIR)

if __name__ == "__main__":
    download_dataset()
