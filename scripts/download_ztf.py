"""Downloads public ZTF science images for training, from several sky regions (sparse to crowded).

Run on your own computer or in Google Colab (the archive must be reachable from there):
    pip install pandas requests
    python scripts/download_ztf.py --per_field 5 --out data/ztf

For each target position it asks the IRSA archive which ZTF images cover it, keeps only images taken
before mid-2019 (before most Starlink launches, so few real trails) in the g and r filters, picks
images from different nights, and downloads them (~38 MB each).
"""
import argparse, io, os, time
import pandas as pd, requests

SEARCH = "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci"
DATA = "https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci"

# (name, RA, Dec, sky type). Galactic plane = crowded, galactic pole = sparse.
FIELDS = [
    ("north_galactic_pole", 192.86, 27.13, "sparse"),
    ("cancer_high_lat",     120.00, 20.00, "sparse"),
    ("original_field_535",  255.58, 12.28, "medium"),
    ("hercules",            250.00, 30.00, "medium"),
    ("aquila_plane",        285.00,  5.00, "crowded"),
    ("cygnus_plane",        305.00, 40.00, "crowded"),
]
JD_MAX = 2458640.5  # 1 June 2019


def file_url(row):
    f = str(row["filefracday"])
    return (f"{DATA}/{f[:4]}/{f[4:8]}/{f[8:]}/ztf_{f}_{int(row['field']):06d}_{row['filtercode']}"
            f"_c{int(row['ccdid']):02d}_{row['imgtypecode']}_q{int(row['qid'])}_sciimg.fits")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_field", type=int, default=5)
    ap.add_argument("--out", default="data/ztf")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for name, ra, dec, sky in FIELDS:
        r = requests.get(SEARCH, params={"POS": f"{ra},{dec}", "ct": "csv"}, timeout=120)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        df = df[(df["obsjd"] < JD_MAX) & (df["filtercode"].isin(["zg", "zr"]))]
        if "infobits" in df:
            df = df[df["infobits"] == 0]          # no known quality problems
        df["night"] = df["obsjd"].round()
        df = df.drop_duplicates("night")            # one image per night
        df = df.sample(min(a.per_field, len(df)), random_state=0)
        print(f"{name}: {len(df)} images")
        for _, row in df.iterrows():
            url = file_url(row)
            path = os.path.join(a.out, url.split("/")[-1])
            if not os.path.exists(path):
                with requests.get(url, stream=True, timeout=300) as resp:
                    resp.raise_for_status()
                    with open(path, "wb") as f:
                        for chunk in resp.iter_content(1 << 20):
                            f.write(chunk)
                time.sleep(1)  # be polite to the archive
            rows.append({"file": os.path.basename(path), "field_name": name, "sky_type": sky,
                         "filter": row["filtercode"], "obsjd": row["obsjd"], "url": url})
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "manifest.csv"), index=False)
    print("saved", len(rows), "images + manifest.csv in", a.out)


if __name__ == "__main__":
    main()
