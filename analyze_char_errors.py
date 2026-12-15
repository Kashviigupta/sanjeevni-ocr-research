import csv
from collections import Counter
from difflib import SequenceMatcher

substitutions = Counter()
deletions = Counter()
insertions = Counter()

with open("research/datasets/paddleocr_rec/test_comparison.csv", newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        actual = row["actual"]
        predicted = row["predicted"]

        matcher = SequenceMatcher(None, actual, predicted)

        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "replace":
                for a, p in zip(actual[i1:i2], predicted[j1:j2]):
                    substitutions[(a, p)] += 1
                for a in actual[i1 + (j2-j1):i2]:
                    deletions[a] += 1
                for p in predicted[j1 + (i2-i1):j2]:
                    insertions[p] += 1
            elif tag == "delete":
                for a in actual[i1:i2]:
                    deletions[a] += 1
            elif tag == "insert":
                for p in predicted[j1:j2]:
                    insertions[p] += 1

print("\nTOP CHARACTER SUBSTITUTIONS")
for (a, p), count in substitutions.most_common(15):
    print(f"{a} -> {p}: {count}")

print("\nTOP DELETIONS")
for char, count in deletions.most_common(10):
    print(f"{char}: {count}")

print("\nTOP INSERTIONS")
for char, count in insertions.most_common(10):
    print(f"{char}: {count}")
