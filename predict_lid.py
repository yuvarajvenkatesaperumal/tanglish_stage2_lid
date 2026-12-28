import json
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from tier1_lid import tag_sentence

MODEL_DIR = "./tier2_lid_model"

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForTokenClassification.from_pretrained(MODEL_DIR)
model.eval()
id2label = model.config.id2label


def predict_tier2(tokens: list[str]) -> list[str]:
    inputs = tokenizer(
        tokens,
        is_split_into_words=True,
        return_tensors="pt",
        truncation=True,
        max_length=128,
    )
    with torch.no_grad():
        logits = model(**inputs).logits
    preds = torch.argmax(logits, dim=-1)[0].tolist()
    word_ids = inputs.word_ids(batch_index=0)

    labels = ["UNKNOWN"] * len(tokens)
    seen = set()
    for idx, w_id in enumerate(word_ids):
        if w_id is not None and w_id not in seen:
            labels[w_id] = id2label[preds[idx]]
            seen.add(w_id)
    return labels


def tag_hybrid(sentence: str) -> dict:
    tier1_result = tag_sentence(sentence)
    tokens_info = tier1_result["tokens"]

    # Only call Tier 2 if at least one token is UNKNOWN
    needs_tier2 = any(t["label"] == "UNKNOWN" for t in tokens_info)
    if needs_tier2:
        raw_tokens = [t["token"] for t in tokens_info]
        tier2_labels = predict_tier2(raw_tokens)
        for info, t2_label in zip(tokens_info, tier2_labels):
            if info["label"] == "UNKNOWN":
                info["label"] = t2_label
                info["source"] = "tier2_model"

    return tier1_result


if __name__ == "__main__":
    test_sentences = [
        "dei meeting-la late-aa varuvaan bro!",
        "iniku officela romba work iruku bro",
        "franklin naalaiku college-ku seekiram varuvaan.",
        "2026 project review 10 am start aagum.",
    ]
    for s in test_sentences:
        print(json.dumps(tag_hybrid(s), indent=2, ensure_ascii=False))