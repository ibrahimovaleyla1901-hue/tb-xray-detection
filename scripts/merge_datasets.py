import os
import shutil
from pathlib import Path

# Base paths
BASE = Path(".")
RAW = BASE / "raw_datasets"
FINAL = BASE / "final_dataset"

# Source folders
sources = {
    "my": RAW / "my_data",
    "shen": RAW / "shenzhen",
    "mont": RAW / "montgomery",
    "tbx": RAW / "tbx11",
}

# Final class folders
final_tb = FINAL / "TB"
final_non_tb = FINAL / "NON_TB"

final_tb.mkdir(parents=True, exist_ok=True)
final_non_tb.mkdir(parents=True, exist_ok=True)

def copy_images(src_folder: Path, dst_folder: Path, prefix: str):
    if not src_folder.exists():
        print(f"Folder not found: {src_folder}")
        return 0

    count = 0
    for file in src_folder.iterdir():
        if file.is_file():
            ext = file.suffix.lower()
            if ext in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
                new_name = f"{prefix}_{file.name}"
                shutil.copy2(file, dst_folder / new_name)
                count += 1
    return count

total_tb = 0
total_non_tb = 0

for prefix, root in sources.items():
    tb_src = root / "TB"
    non_tb_src = root / "NON_TB"

    tb_count = copy_images(tb_src, final_tb, prefix)
    non_tb_count = copy_images(non_tb_src, final_non_tb, prefix)

    total_tb += tb_count
    total_non_tb += non_tb_count

    print(f"{prefix}: TB={tb_count}, NON_TB={non_tb_count}")

print("-" * 40)
print(f"FINAL TB: {total_tb}")
print(f"FINAL NON_TB: {total_non_tb}")
print(f"TOTAL: {total_tb + total_non_tb}")