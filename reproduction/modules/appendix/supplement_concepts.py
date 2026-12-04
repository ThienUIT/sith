"""Compare the textual, coefficient-bearing examples in Tables 7–12."""

import re
import unicodedata

from pypdf import PdfReader
import torch

from compare_results import REPO, RUN, write_csv
from paper_reference import PDF
from paths import DATA_ROOT, CODES


HEADS = ((22, 2), (22, 3), (23, 0), (23, 4), (23, 8), (23, 11))
RANK_HEADER = re.compile(r"\b([1-5])(?:st|nd|rd|th)\s+Singular Vector", re.I)
COEFFICIENT = re.compile(r"\(\s*([0-9]\.\d{4})\s*\)")


def normalize(text):
    canonical = unicodedata.normalize("NFKC", text)
    return " ".join(canonical.lower().replace("’", "'").split())


def examples(page):
    headers = {}
    tokens = []

    def capture(text, cm, tm, font, size):
        rank = RANK_HEADER.search(text)
        if rank:
            headers[int(rank[1]) - 1] = tm[5]
        if text.strip() and 170 <= tm[4] < 441 and 65 < tm[5] < 645:
            tokens.append((tm[4], tm[5], text))

    page.extract_text(visitor_text=capture)
    assert len(headers) == 5, headers
    for rank, upper in sorted(headers.items()):
        lower = headers.get(rank + 1, 65)
        for side in ("left", "right"):
            text = " ".join(t for x, y, t in tokens if lower + 2 < y < upper - 2 and (x < 310) == (side == "left"))
            for order, entry in enumerate(text.replace("\n", " ").split("•")[1:], 1):
                coeff = COEFFICIENT.search(entry)
                if coeff:
                    term = re.sub(r"-\s+(?=\w)", "", entry[:coeff.start()])
                    yield rank, side, order, normalize(term), float(coeff[1])


def main():
    reader = PdfReader(PDF)
    dictionary = (DATA_ROOT / "dictionaries/conceptnet.txt").read_text(encoding="utf-8").splitlines()
    rows = []
    for table, (layer, head) in enumerate(HEADS, 7):
        codes = {}
        for side in ("left", "right"):
            path = CODES / f"layer-{layer}_{side}_foldln_conceptnet_comp-0.3_sparsity-5.pt"
            if path.exists():
                codes[side] = torch.load(path, weights_only=True, map_location="cpu")
        for rank, side, order, term, weight in examples(reader.pages[table + 14]):
            if side not in codes or not 1 <= order <= 5:
                continue
            cached = codes[side]
            local_term = normalize(dictionary[int(cached["indices"][head, rank, order - 1])])
            local_weight = float(cached["scores"][head, rank, order - 1])
            rows.append({"table": table, "layer": layer, "head": head, "rank": rank, "side": side,
                         "order": order, "paper_concept": term,
                         "paper_weight": weight, "local_weight": local_weight,
                         "concept_match": term == local_term,
                         "rounded_weight_match": weight == round(local_weight, 4)})
    if rows:
        write_csv("supplement-concepts-comparison.csv", rows)


if __name__ == "__main__":
    main()
