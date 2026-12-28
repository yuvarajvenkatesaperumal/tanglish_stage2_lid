import json
from tier1_lid import tag_sentence

INPUT_FILE = "raw_sentences.txt"
OUTPUT_FILE = "lid_dataset.jsonl"


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    unknown_count = 0
    total_tokens = 0

    with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
        for line in lines:
            result = tag_sentence(line)
            tokens = [t["token"] for t in result["tokens"]]
            labels = [t["label"] for t in result["tokens"]]

            total_tokens += len(labels)
            unknown_count += labels.count("UNKNOWN")

            record = {"tokens": tokens, "labels": labels}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Saved {len(lines)} sentences to {OUTPUT_FILE}")
    print(f"Total tokens: {total_tokens} | UNKNOWN tokens to review: {unknown_count}")


if __name__ == "__main__":
    main()