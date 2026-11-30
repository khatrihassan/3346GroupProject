from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps


IMG_DIR = Path("data/ISIC_2024_Training_Input") 
OUT_DIR = Path("data/processed_128") #resized images go here
SIZE = 128 #images become 128x128                                
QUALITY = 95                               
LIMIT = 1000 #can change this to test on a small sample                              
WORKERS = 8

def process(isic_id):
    src = IMG_DIR / f"{isic_id}.jpg"
    dst = OUT_DIR / f"{isic_id}.jpg"
    
    try:
        with Image.open(src) as im:
            im = im.convert("RGB")
            w, h = im.size
            if not dst.exists():
                im = ImageOps.pad(im, (SIZE, SIZE), method=Image.BICUBIC, color=(0, 0, 0))
                im.save(dst, quality=QUALITY)
        return isic_id, w, h, None
    except Exception as e: #catches any file errors
        return isic_id, None, None, repr(e)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    
    splits = {name: pd.read_csv(f"splits/{name}.csv") for name in ["train", "val", "test"]}
    all_ids = pd.concat([s["isic_id"] for s in splits.values()]).tolist()
    if LIMIT:
        all_ids = all_ids[:LIMIT]

    with ProcessPoolExecutor(WORKERS) as pool:
        results = list(pool.map(process, all_ids, chunksize=256))

    report = pd.DataFrame(results, columns=["isic_id", "orig_w", "orig_h", "error"])
    bad = report[report["error"].notna()]
    report.to_csv("preprocess_report.csv", index=False)
    print(f"Processed {len(report) - len(bad)} / {len(report)} images; {len(bad)} failed")
    
    if len(bad):
        print(bad.head(10).to_string(index=False))

    print("Original sizes (width):\n", report["orig_w"].describe())
    print("Original sizes (height):\n", report["orig_h"].describe())

    failed = set(bad["isic_id"])
    for name, frame in splits.items():
        clean = frame[~frame["isic_id"].isin(failed)]
        clean.to_csv(f"splits/{name}_clean.csv", index=False)

if __name__ == "__main__":  
    main()