import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split

BASE = Path(".")
FINAL = BASE / "final_dataset"
SPLIT = BASE / "split_dataset"

classes = ["TB", "NON_TB"]

for split_name in ["train", "val", "test"]:
    for cls in classes:
        (SPLIT / split_name / cls).mkdir(parents=True, exist_ok=True)

def get_files(folder):
    return [f for f in folder.iterdir() if f.is_file()]

for cls in classes:
    files = get_files(FINAL / cls)

    train_files, temp_files = train_test_split(
        files,
        test_size=0.30,
        random_state=42
    )

    val_files, test_files = train_test_split(
        temp_files,
        test_size=0.50,
        random_state=42
    )

    for f in train_files:
        shutil.copy2(f, SPLIT / "train" / cls / f.name)

    for f in val_files:
        shutil.copy2(f, SPLIT / "val" / cls / f.name)

    for f in test_files:
        shutil.copy2(f, SPLIT / "test" / cls / f.name)

    print(f"{cls}:")
    print(f"  train = {len(train_files)}")
    print(f"  val   = {len(val_files)}")
    print(f"  test  = {len(test_files)}")