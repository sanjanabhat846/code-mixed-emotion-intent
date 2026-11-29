
import json
import matplotlib.pyplot as plt
from pathlib import Path

# Project dataset paths
files = {
    "Kannada-English": "data/interim/kannada_english_real_interim.jsonl",
    "Hindi-English": "data/interim/hindi_english_real_interim.jsonl"
}

counts = {}
language_counts = {}

for language, filename in files.items():
    count = 0
    with open(filename, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                count += 1
                for tag in record.get("token_language_tags", []):
                    name = tag.get("tag", "OTHER")
                    language_counts[name] = language_counts.get(name, 0) + 1
    counts[language] = count

Path("reports/graphs").mkdir(parents=True, exist_ok=True)

# Graph 1: Dataset size
plt.figure(figsize=(8, 5))
plt.bar(counts.keys(), counts.values())
plt.title("Dataset Size by Language Pair")
plt.xlabel("Language Pair")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig("reports/graphs/dataset_size.png")
plt.close()

# Graph 2: Dataset distribution
plt.figure(figsize=(7, 7))
plt.pie(counts.values(), labels=counts.keys(),
        autopct="%1.1f%%", startangle=90)
plt.title("Language Pair Distribution")
plt.tight_layout()
plt.savefig("reports/graphs/language_distribution.png")
plt.close()

# Graph 3: Token-level language tags
if language_counts:
    plt.figure(figsize=(8, 5))
    plt.bar(language_counts.keys(), language_counts.values())
    plt.title("Token-Level Language Distribution")
    plt.xlabel("Language Tag")
    plt.ylabel("Token Count")
    plt.tight_layout()
    plt.savefig("reports/graphs/token_language_distribution.png")
    plt.close()

print("Graphs generated successfully!")
print("Saved inside reports/graphs/")
