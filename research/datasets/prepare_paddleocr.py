import csv
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "RxHandBD"
OUTPUT = ROOT / "paddleocr_rec"

SEED = 42
VAL_RATIO = 0.10

random.seed(SEED)


def read_dataset(csv_path, image_dir):
    samples = []

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            filename = row["Images"].strip()
            text = row["Text"].strip()
            image_path = image_dir / filename

            if not image_path.is_file():
                raise FileNotFoundError(f"Missing image: {image_path}")

            if not text:
                raise ValueError(f"Empty transcription: {filename}")

            if "\t" in text or "\n" in text or "\r" in text:
                raise ValueError(f"Invalid transcription characters: {filename}")

            samples.append((image_path, filename, text))

    return samples


def prepare_split(samples, split_name):
    image_output = OUTPUT / split_name
    image_output.mkdir(parents=True, exist_ok=True)

    label_path = OUTPUT / f"{split_name}.txt"

    with open(label_path, "w", encoding="utf-8", newline="\n") as f:
        for source_path, filename, text in samples:
            destination = image_output / filename

            shutil.copy2(source_path, destination)

            relative_path = f"{split_name}/{filename}"
            f.write(f"{relative_path}\t{text}\n")

    print(f"{split_name}: {len(samples)} samples")


train_samples = read_dataset(
    SOURCE / "Train_Label.csv",
    SOURCE / "Train_Set"
)

test_samples = read_dataset(
    SOURCE / "Test_Labels.csv",
    SOURCE / "Test_Set"
)

random.shuffle(train_samples)

val_count = max(1, round(len(train_samples) * VAL_RATIO))

val_samples = train_samples[:val_count]
training_samples = train_samples[val_count:]

OUTPUT.mkdir(parents=True, exist_ok=True)

prepare_split(training_samples, "train")
prepare_split(val_samples, "val")
prepare_split(test_samples, "test")

print("\nDataset preparation completed.")
print(f"Output: {OUTPUT}")
print(f"Total: {len(training_samples) + len(val_samples) + len(test_samples)}")
