import json
import re
import nltk
from nltk.corpus import words

nltk.download("words", quiet=True)
ENGLISH_WORDS = {w.lower() for w in words.words() if len(w) > 2 and w.islower()} | {
    "a", "i", "am", "an", "as", "at", "be", "by", "do", "go", "he", "hi",
    "if", "in", "is", "it", "me", "my", "no", "of", "ok", "on", "or", "so",
    "to", "up", "us", "we", "bro", "clg", "okay", "pdf", "app"
}
KNOWN_NAMES = {
    "franklin", "yuvraj", "yuvaraj", "vinod", "vinodh",
    "ravi", "karthik", "priya", "suresh", "divya",
    "arun", "meena", "vijay", "kavya"
}
# 2. Common Tamil suffixes/clitics sorted longest-first
TAMIL_SUFFIXES = [
    "lerndhu", "ilirundhu", "udaiya", "ukku", "dhaan", "dhan", "than",
    "ley", "oda", "ula", "kku", "la", "ku", "aa", "ah", "um", "il", "ai"
]

# 3. High-frequency pure Tamil words in Roman script (optional fast lookup)
KNOWN_TAMIL_ROM = {
    "dei", "da", "di", "inga", "anga", "eppo", "enna", "apdi", "appadi",
    "solla", "varuvaan", "varren", "iniku", "romba", "koodadhu", "poven","kudu"
}


def classify_token_tier1(token: str) -> tuple[str, str]:
    """Returns (label, source). Returns ('UNKNOWN', 'tier2_needed') when unsure."""
    lower = token.lower()

    # Rule 1: URLs, numbers, punctuation, symbols, emojis -> NE/SYM
    if re.match(r"^(https?://\S+|www\.\S+|\d+|[^\w\s]+)$", token):
        return "NE/SYM", "tier1_regex"

    # Rule 2: Hyphenated mixed token (e.g., meeting-la, late-aa, clg-ku) -> MIXED
    # Rule 2: Hyphenated mixed token (e.g., meeting-la, late-aa, franklin-oda) -> MIXED
    if "-" in lower:
        parts = lower.split("-", 1)
        if (parts[0] in ENGLISH_WORDS or parts[0] in KNOWN_NAMES) and parts[1] in TAMIL_SUFFIXES:
            return "MIXED", "tier1_hyphen_rule"
    # Rule 3: Glued mixed token (e.g., officela, clgku, friendoda) -> MIXED
    if lower not in ENGLISH_WORDS:
        for suf in TAMIL_SUFFIXES:
            if lower.endswith(suf) and len(lower) > len(suf) + 1:
                stem = lower[: -len(suf)]
                if stem in ENGLISH_WORDS:
                    return "MIXED", "tier1_suffix_rule"
    # Rule 3b: Known people names -> NE/SYM (checked before ENGLISH_WORDS)
    if lower in KNOWN_NAMES:
        return "NE/SYM", "tier1_name_dict"
    
   
   # Rule 5: High-confidence known Tanglish word
    if lower in KNOWN_TAMIL_ROM:
        return "TA-ROM", "tier1_dict"
       
    # Rule 4: Pure English word (protects words like 'late' from transliteration)
    if lower in ENGLISH_WORDS:
        return "EN", "tier1_dict"

    

    # Anything ambiguous or unseen goes to Tier 2 model
    return "UNKNOWN", "tier2_needed"


def tag_sentence(sentence: str) -> dict:
    # Split words while keeping punctuation separate
    tokens = re.findall(r"https?://\S+|www\.\S+|[\w]+(?:-[\w]+)*|[^\w\s]", sentence)
    results = []
    for tok in tokens:
        label, source = classify_token_tier1(tok)
        results.append({"token": tok, "label": label, "source": source})
    return {"input": sentence, "tokens": results}


if __name__ == "__main__":
    samples = [
        "dei meeting-la late-aa varuvaan bro!",
        "iniku officela romba work iruku bro",
        "2026 project review 10 am start aagum."
    ]
    for s in samples:
        print(json.dumps(tag_sentence(s), indent=2))