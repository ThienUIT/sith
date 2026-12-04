"""Export the six Figure 8 conditions as a blind binary-judging packet."""

import hashlib
import itertools
import json
from pathlib import Path
import random


from paths import RUN

ROOT = RUN / "hybrid"
CONFIGURATIONS = {
    "flowers-lora": ("flowers-102", "lora"),
    "flowers-full-vo": ("flowers-102", "full-vo"),
    "pets-lora": ("oxford-iiit-pet", "lora"),
    "pets-full-vo": ("oxford-iiit-pet", "full-vo"),
    "cub-lora": ("cub-200", "lora"),
    "cub-full-vo": ("cub-200", "full-vo"),
}
PAPER_ALIGNMENT_PCT = {
    "flowers-lora": 75.78,
    "flowers-full-vo": 81.84,
    "pets-lora": 68.75,
    "pets-full-vo": 80.66,
    "cub-lora": 70.51,
    "cub-full-vo": 75.00,
}
RUBRICS = {
    "flowers-102": "Decide whether at least one concept relates to flowers or nature. "
                   "Relevant concepts include flowers and their parts, gardening, plants, trees, and outdoor natural environments.",
    "oxford-iiit-pet": "Decide whether at least one concept relates to pets or animals. "
                      "Relevant concepts include pet or animal types, breeds, care, and behavior.",
    "cub-200": "Decide whether at least one concept relates to birds or animals. "
               "Relevant concepts include bird or animal types, environments, behavior, and features such as feathers, wings, or paws.",
}


def write_json(path, payload):
    data = (json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    if path.is_file():
        if path.read_bytes() != data:
            raise FileExistsError(f"Different contents at {path}.")
    else:
        with path.open("xb") as file:
            file.write(data)
    return hashlib.sha256(data).hexdigest()


def main():
    slots = set(itertools.product(range(20, 24), range(16), range(1, 9)))
    rows, sources = [], {}
    for job, (domain, method) in CONFIGURATIONS.items():
        path = ROOT / "runs" / f"{job}-full-seed11-verified.json"
        raw = path.read_bytes()
        sources[job] = {"path": path.relative_to(ROOT).as_posix(), "sha256": hashlib.sha256(raw).hexdigest()}
        source = json.loads(raw)
        explanations = [row for row in source["explanations"] if row["arm"] == "delta_vo"]
        indices = {(row["layer"], row["head"], row["rank"]) for row in explanations}
        if len(explanations) != 512 or indices != slots:
            raise ValueError(f"Incomplete delta-VO vectors in {path.name}.")
        for row in explanations:
            concepts = row["concepts"]
            if not concepts or not all(isinstance(concept, str) and concept.strip() for concept in concepts):
                raise ValueError(f"Invalid explanation at {path.name} head {row['head']} rank {row['rank']}.")
            rows.append((job, domain, method, row, concepts))

    random.Random(61).shuffle(rows)
    items, key = [], {}
    for index, (job, domain, method, row, concepts) in enumerate(rows, 1):
        uid = f"f8-{index:04d}"
        items.append({"id": uid, "domain": domain, "concepts": concepts})
        key[uid] = {"job": job, "domain": domain, "method": method,
                    **{field: row[field] for field in ("layer", "head", "rank")}}

    packet = ROOT / "figure8-judge-input.json"
    sha256 = write_json(packet, {
        "paper_tables": [25, 26, 27],
        "instruction": "Return only \"Decision: yes\" or \"Decision: no\". "
                       "Use yes when at least one concept satisfies the domain rubric.",
        "rubrics": RUBRICS,
        "items": items,
    })
    write_json(ROOT / "figure8-judge-key.json", {
        "packet_sha256": sha256,
        "paper_alignment_pct": PAPER_ALIGNMENT_PCT,
        "paper_values_source": "Figure 8 on PDF page 8. Values read from the six vector bar heights.",
        "sources": sources,
        "items": key,
    })
    print(f"Exported {len(items)} blind items in {packet.name}, 512 per configuration.")


if __name__ == "__main__":
    main()
