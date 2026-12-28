import json
from collections import Counter

DATA_FILE = "lid_dataset.jsonl"
MAP_FILE = "word_labels.json"

KEY_MAP = {"1": "EN", "2": "TA-ROM", "3": "MIXED", "4": "NE/SYM"}

# Load dataset
rows = []
with open(DATA_FILE, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            rows.append(json.loads(line))

# Count remaining UNKNOWN words
unknown_counter = Counter()
for row in rows:
    for tok, lab in zip(row["tokens"], row["labels"]):
        if lab == "UNKNOWN":
            unknown_counter[tok.lower()] += 1

print(f"Found {len(unknown_counter)} unique UNKNOWN words "
      f"({sum(unknown_counter.values())} total occurrences).")

# Load previously saved word decisions (so you can stop & resume anytime)
try:
    with open(MAP_FILE, "r", encoding="utf-8") as f:
        word_map = json.load(f)
except FileNotFoundError:
    word_map = {}

print("\nPress: 1=EN | 2=TA-ROM | 3=MIXED | 4=NE/SYM | s=skip | q=save & quit\n")

for word, count in unknown_counter.most_common():
    if word in word_map:
        continue
    choice = input(f"'{word}' (appears {count}x) -> ").strip().lower()
    if choice == "q":
        break
    if choice == "s" or choice not in KEY_MAP:
        continue
    word_map[word] = KEY_MAP[choice]

# Save your word dictionary
with open(MAP_FILE, "w", encoding="utf-8") as f:
    json.dump(word_map, f, indent=2, ensure_ascii=False)

# Apply saved labels back across the whole dataset
updated = 0
remaining = 0
with open(DATA_FILE, "w", encoding="utf-8") as out:
    for row in rows:
        for i, (tok, lab) in enumerate(zip(row["tokens"], row["labels"])):
            if lab == "UNKNOWN":
                key = tok.lower()
                if key in word_map:
                    row["labels"][i] = word_map[key]
                    updated += 1
                else:
                    remaining += 1
        out.write(json.dumps(row, ensure_ascii=False) + "\n")

print(f"\nDone! Auto-filled {updated} tokens. Remaining UNKNOWN: {remaining}")