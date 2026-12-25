"""Prepare the Egyptian Arabic data for intent classification, NER and slot filling."""
import argparse
import csv
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUT = ROOT / "output" / "clean_data"
INTENTS = ("Booking", "Order", "Inquiry", "Cancellation", "Modification")
DOMAINS = ("Transportation", "Food", "Shopping", "Accommodation", "Healthcare", "Appointments")
QUOTAS = {"train": 630, "validation": 135, "test": 135}  # Per domain and intent
AUGMENTED = 90  # Included in the training quota
JSON_FIELDS = ("Tokens", "BIO_Tags", "Entities", "Slots", "Offsets")
FIELD = re.compile(r"\{(\w+)\}")
TOKEN = re.compile(r"[^\s،؟!.,:;؛]+|[^\w\s]")
ALPHABET = str.maketrans("أإآٱىة٠١٢٣٤٥٦٧٨٩", "اااايه0123456789", "ـ")


def clean(text):
    """Keep dialect and numeric spelling in the actual sentence."""
    text = unicodedata.normalize("NFC", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    return re.sub(r" +([،؟!.])", r"\1", " ".join(text.split()))


def key(text):
    """A stricter comparison for duplicates only. Never used as training input."""
    text = clean(text).lower().translate(ALPHABET)
    return re.sub(r"[^\w]+", " ", re.sub("[\u064b-\u065f]", "", text)).strip()


def short_id(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load_sources():
    vocab = json.loads((DATA / "values.json").read_text(encoding="utf-8"))
    for entry in vocab.values():
        entry["values"] = list(dict.fromkeys(clean(v) for v in entry["values"] if clean(v)))
    groups, owners = defaultdict(list), {}
    with (DATA / "templates.csv").open(encoding="utf-8-sig", newline="") as handle:
        for line, row in enumerate(csv.DictReader(handle), 2):
            group = row["Domain"], row["Intent"], row["Split"]
            template = clean(row["Template"])
            shape = key(FIELD.sub(" SLOT ", template))
            if shape in owners:
                raise ValueError(f"Repeated template at rows {owners[shape]} and {line}")
            owners[shape] = line
            fields = FIELD.findall(template)
            if not fields or re.search(r"[{}]", FIELD.sub("", template)):
                raise ValueError(f"Invalid template at row {line}")
            for name in fields:
                if not vocab[name.removeprefix("old_")]["values"]:
                    raise ValueError(f"Empty vocabulary for {name}")
            groups[group].append(template)
    expected = set(product(DOMAINS, INTENTS, QUOTAS))
    if set(groups) != expected:
        raise ValueError(f"Missing or unexpected groups: {expected ^ set(groups)}")
    return vocab, groups


@lru_cache(maxsize=1)
def destination_prefixes():
    vocab = json.loads((DATA / "values.json").read_text(encoding="utf-8"))
    return {"ل" + city.split()[0] for city in vocab["direct"]["values"]}


def tokenize(text):
    """Recover the same token boundaries from raw messages, without gold labels."""
    words = []
    prefixes = destination_prefixes()
    for word in TOKEN.findall(clean(text)):
        if word in prefixes:
            words.extend(("ل", word[1:]))
        else:
            words.append(word)
    return words


def sample_fields(template, vocab, rng):
    fields = {}
    for name in FIELD.findall(template):
        entry = vocab[name.removeprefix("old_")]
        role = ("old_" if name.startswith("old_") else "") + entry["slot"]
        fields[name] = (role, rng.choice(entry["values"]))
    return fields


def compatible(slots):
    if "origin" in slots and key(slots["origin"]) == key(slots.get("destination", "")):
        return False
    for name in slots:
        if name.startswith("old_"):
            new = name[4:]
            if new not in slots or key(slots[name]) == key(slots[new]):
                return False
    return True


def annotate(template, fields):
    """Mark fields as the sentence is assembled. Repeated words need no text search."""
    tokens, tags, offsets, entities, slots = [], [], [], [], {}
    parts = []
    pos = 0
    for i, part in enumerate(FIELD.split(template)):
        role, value = fields[part] if i % 2 else (None, part)
        start = len(tokens)
        kind = role.removeprefix("old_").upper() if role else None
        for match in TOKEN.finditer(value):
            prefix = "B-" if len(tokens) == start else "I-"
            tokens.append(match.group())
            tags.append(prefix + kind if kind else "O")
            offsets.append([pos + match.start(), pos + match.end()])
        if role:
            if role in slots or len(tokens) == start:
                raise ValueError(f"Empty or repeated slot {role}: {template}")
            slots[role] = value
            entities.append(dict(type=kind, value=value, start=start, end=len(tokens)))
        parts.append(value)
        pos += len(value)
    text = "".join(parts)
    return dict(Sentence=text, Tokens=tokens, BIO_Tags=tags, Entities=entities,
                Slots=slots, Offsets=offsets)


# Change only words outside the annotated spans. Recompute all positions afterwards.
VARIANTS = {"عايز": "عاوز", "عايزة": "عاوزه", "عاوز": "عايز", "عايزين": "عاوزين",
            "ممكن": "ينفع", "ياريت": "يا ريت", "الغي": "كنسل", "عشان": "علشان",
            "محتاج": "عايز", "محتاجة": "عايزة", "لو سمحت": "بعد إذنك"}
INTRO = ("بعد إذنك، ", "لو سمحت، ", "معلش، ", "بقولك، ", "من فضلك، ")


def augment(template, rng):
    choices = []
    for word, variant in VARIANTS.items():
        changed = re.sub(r"(?<!\w)" + word + r"(?!\w)", variant, template, count=1)
        if changed != template:
            choices.append(changed)
    if choices:
        return rng.choice(choices)
    if template.startswith(INTRO) or template.startswith(("لو سمحت", "من فضلك", "معلش")):
        return template + " لو ينفع"
    return rng.choice(INTRO) + template


def make_group(group, templates, vocab, seen, rng):
    domain, intent, split = group
    extra = AUGMENTED if split == "train" else 0
    rows, parents = [], []
    for index in range(QUOTAS[split] - extra):
        template = templates[index % len(templates)]
        for _ in range(1000):
            fields = sample_fields(template, vocab, rng)
            if not compatible(dict(fields.values())):
                continue
            row = annotate(template, fields)
            signature = key(row["Sentence"])
            if signature not in seen:
                break
        else:
            raise ValueError(f"Not enough distinct combinations for {template}")
        seen.add(signature)
        row.update(Intent=intent, Domain=domain, Split=split, ID=short_id(row["Sentence"]),
                   Template_ID=short_id(template), Parent_ID="")
        parents.append((template, fields, row))
        rows.append(row)

    if extra:
        rng.shuffle(parents)
        for template, fields, parent in parents:
            row = annotate(augment(template, rng), fields)
            signature = key(row["Sentence"])
            if signature in seen:
                continue
            seen.add(signature)
            row.update(Intent=intent, Domain=domain, Split=split, ID=short_id(row["Sentence"]),
                       Template_ID=parent["Template_ID"], Parent_ID=parent["ID"])
            rows.append(row)
            if len(rows) == QUOTAS[split]:
                break
    if len(rows) != QUOTAS[split]:
        raise ValueError(f"Could not fill {group}")
    return rows


def validate_row(row):
    text, tokens, tags = row["Sentence"], row["Tokens"], row["BIO_Tags"]
    offsets, entities, slots = row["Offsets"], row["Entities"], row["Slots"]
    if not tokens or len(tokens) != len(tags) or len(tokens) != len(offsets):
        raise ValueError("Token, BIO and offset counts must match")
    if tokens != tokenize(text):
        raise ValueError("Tokens cannot be reproduced from the sentence")
    pos = 0
    for word, (a, b) in zip(tokens, offsets):
        if not (pos <= a < b <= len(text)) or text[pos:a].strip() or text[a:b] != word:
            raise ValueError("Incorrect token offsets")
        pos = b
    if text[pos:].strip() or clean(text) != text:
        raise ValueError("Incomplete or unclean sentence")
    expected = ["O"] * len(tokens)
    if not entities or len(entities) != len(slots) or not compatible(slots):
        raise ValueError("Missing or incompatible slots")
    pos = 0
    for entity, (role, value) in zip(entities, slots.items()):
        a, b = entity["start"], entity["end"]
        if not pos <= a < b <= len(tokens):
            raise ValueError("Overlapping or invalid entities")
        kind = role.removeprefix("old_").upper()
        surface = text[offsets[a][0]:offsets[b-1][1]]
        if entity["type"] != kind or value != surface or entity["value"] != surface:
            raise ValueError("Slot, entity and sentence disagree")
        expected[a:b] = ["B-" + kind] + ["I-" + kind] * (b - a - 1)
        pos = b
    if tags != expected:
        raise ValueError("Invalid BIO sequence")


def audit(rows):
    ids, seen, owners, patterns = {}, set(), {}, {}
    counts, types, augmented = Counter(), Counter(), Counter()
    for row in rows:
        validate_row(row)
        signature = key(row["Sentence"])
        if signature in seen or row["ID"] in ids or row["ID"] != short_id(row["Sentence"]):
            raise ValueError("Duplicate sentence or invalid ID")
        seen.add(signature)
        ids[row["ID"]] = row
        split, tid = row["Split"], row["Template_ID"]
        shape = key(" ".join(t if tag == "O" else "SLOT"
                             for t, tag in zip(row["Tokens"], row["BIO_Tags"])
                             if not tag.startswith("I-")))
        if owners.setdefault(tid, split) != split or patterns.setdefault(shape, split) != split:
            raise ValueError(f"Template shared between splits: {row['Sentence']}")
        group = row["Domain"], row["Intent"], split
        counts[group] += 1
        types.update(e["type"] for e in row["Entities"])
        if row["Parent_ID"]:
            augmented[group] += 1
    for row in rows:
        if row["Parent_ID"]:
            parent = ids.get(row["Parent_ID"])
            same = ("Intent", "Domain", "Split", "Template_ID", "Slots")
            if (row["Split"] != "train" or not parent or parent["Parent_ID"]
                    or any(row[k] != parent[k] for k in same)):
                raise ValueError("Invalid augmentation lineage")
    expected = {(d, i, s): QUOTAS[s] for d, i, s in product(DOMAINS, INTENTS, QUOTAS)}
    if counts != expected or augmented != {(d, i, "train"): AUGMENTED for d, i in product(DOMAINS, INTENTS)}:
        raise ValueError("Incorrect balance or augmentation count")
    return dict(total=len(rows), unique_sentences=len(seen), augmented_train=sum(augmented.values()),
                splits=dict(Counter(r["Split"] for r in rows)),
                intents=dict(Counter(r["Intent"] for r in rows)),
                domains=dict(Counter(r["Domain"] for r in rows)),
                templates_per_split=dict(Counter(owners.values())), entity_counts=dict(types),
                rows_per_intent_and_domain=QUOTAS)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            for field in JSON_FIELDS:
                row[field] = json.loads(row[field])
            yield row


def write_csv(path, rows):
    columns = ["Sentence", "Intent", "Domain", *JSON_FIELDS, "Split", "ID", "Template_ID", "Parent_ID"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, separators=(",", ":"))
                             if k in JSON_FIELDS else v for k, v in row.items()})


def prepare(out=OUTPUT, seed=42):
    vocab, groups = load_sources()
    out, rng = Path(out), random.Random(seed)
    seen, rows = set(), []
    for split in QUOTAS:
        part = []
        for domain, intent in product(DOMAINS, INTENTS):
            group = domain, intent, split
            part.extend(make_group(group, groups[group], vocab, seen, rng))
        rng.shuffle(part)
        rows.extend(part)
    report = audit(rows)
    out.mkdir(parents=True, exist_ok=True)
    for split in QUOTAS:
        write_csv(out / f"{split}_dataset.csv", (r for r in rows if r["Split"] == split))
    write_csv(out / "dataset.csv", rows)
    report.update(seed=seed, source="Synthetic Egyptian Arabic. No production messages.")
    (out / "quality_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = prepare(args.out, args.seed)
    print("Validated", result["total"], "messages", result["splits"])
    print("Saved to", args.out.resolve())
