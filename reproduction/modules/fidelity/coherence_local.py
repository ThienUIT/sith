"""Measure concept-pair coherence for Figures 3, 10 and 11 and compare the blind pilot."""

import csv
import json
import re
import sys
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from judge_paths import coherence_pilot_scores
from paths import DATA_ROOT, CODES, REPO, RUN, TOOLS

from coherence_packet import validate_scores
from waterbirds_packet import sha256

OUT = RUN / "hybrid" / "local-completion"
HYBRID = OUT.parent
ROOT = CODES
STOP = {"a", "an", "the", "of", "for", "in", "on", "is", "and", "to", "or", "with", "as"}


def code_name(layer, side, method, k):
    return ROOT / f"layer-{layer}_{side}_foldln_conceptnet_{method}_sparsity-{k}.pt"


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        output = csv.DictWriter(file, fieldnames=list(rows[0]))
        output.writeheader()
        output.writerows(rows)


def rho(a, b):
    value = spearmanr(a, b).statistic
    return float(value) if np.isfinite(value) else None


def analyze_pilot(vectors):
    packet_path = HYBRID / "coherence-packet.json"
    scores_path = coherence_pilot_scores()
    pilot = validate_scores(packet_path, scores_path)
    packet = json.loads(packet_path.read_bytes())
    key = json.loads((HYBRID / "coherence-key.json").read_bytes())
    assert key["packet_sha256"] == pilot["packet_sha256"]
    assert packet["dictionary_sha256"] == sha256(DATA_ROOT / "dictionaries/conceptnet.txt")
    for name, digest in packet["code_sha256"].items():
        method, k = name.split("/k=")
        assert sha256(code_name(23, "right", method, int(k))) == digest

    rows = []
    for id_, judged in pilot["ordered"].items():
        meta = key["mapping"][id_]
        vector_grid = vectors[(meta["layer"], "right", meta["method"], meta["k"])]
        index = meta["head"] * 64 + meta["sv"]
        cosine = float(vector_grid["cosine"][index])
        rows.append({"id": id_, **meta, "cosine": cosine if np.isfinite(cosine) else None,
                     "active": int(vector_grid["active"][index]), **judged})
    complete = [row for row in rows if row["cosine"] is not None]
    assert len(rows) == 120
    comparisons = []
    for k in (5, 20):
        by_method = {}
        for method in ("topk", "omp", "comp-0.2", "comp-0.3", "comp-0.4"):
            subset = [r for r in rows if (r["method"], r["k"]) == (method, k)]
            assert len(subset) == 12
            by_method[method] = {(r["head"], r["sv"]): r for r in subset}
        for method in ("topk", "omp"):
            reference = by_method[method]
            treatment = by_method["comp-0.3"]
            assert reference.keys() == treatment.keys()
            pairs = [(reference[x], treatment[x]) for x in reference
                     if reference[x]["cosine"] is not None and treatment[x]["cosine"] is not None]
            comparisons.append({"k": k, "reference": method, "candidate": "comp-0.3", "paired_n": len(pairs),
                                "cosine_delta": float(np.mean([b["cosine"]-a["cosine"] for a,b in pairs])),
                                "score_delta": float(np.mean([b["score"]-a["score"] for a,b in pairs]))})
    summary = {
        "n_judged": len(rows), "n_with_positive_pairs": len(complete),
        "spearman_cosine_vs_score": rho([r["cosine"] for r in complete], [r["score"] for r in complete]),
        "spearman_cosine_vs_expected_score": rho([r["cosine"] for r in complete], [r["expected"] for r in complete]),
        "judge": pilot["judge"], "pilot_packet_sha256": pilot["packet_sha256"],
        "paired_comparisons": comparisons,
    }
    return rows, summary


def main():
    torch.set_num_threads(4)
    model_data = DATA_ROOT / "models/ViT-L-14/laion2b_s32b_b82k"
    dictionary = torch.load(model_data / "dictionaries/conceptnet.pt", weights_only=True, map_location="cpu", mmap=True)
    names = (DATA_ROOT / "dictionaries/conceptnet.txt").read_text(encoding="utf-8").splitlines()
    assert len(names) == len(dictionary)
    with (RUN / "figure-comparison.csv").open(encoding="utf-8", newline="") as file:
        grid = [x for x in csv.DictReader(file) if x["figure"] in ("3", "10", "11")]
    assert len(grid) == 88

    @lru_cache(maxsize=150000)
    def tokens(index):
        return frozenset(re.findall(r"\w+", names[index].casefold())) - STOP

    vectors, rows = {}, []
    for a in grid:
        layer, side, method, k = int(a["layer"]), a["side"], a["method"], int(a["k"])
        source = code_name(layer, side, method, k)
        code = torch.load(source, weights_only=True, map_location="cpu")
        weights, indices = code["scores"].reshape(-1, k), code["indices"].reshape(-1, k)
        assert weights.shape == indices.shape == (1024, k)
        assert torch.isfinite(weights).all() and indices.min() >= 0 and indices.max() < len(dictionary)
        cosine, active, repeated, duplicates = [], [], [], []
        for wi, ix in zip(weights.split(64), indices.split(64), strict=True):
            mask = wi > 0
            count = mask.sum(dim=1)
            normalized = F.normalize(dictionary[ix], dim=-1)
            # ||sum e_i||^2 - sum ||e_i||^2 equals twice the sum of pair cosines.
            normalized.mul_(mask.unsqueeze(-1))
            pair_sum = normalized.sum(dim=1).square().sum(dim=-1) - normalized.square().sum(dim=(1, 2))
            values = (pair_sum / (count * (count-1)).clamp_min(1)).masked_fill(count < 2, float("nan"))
            cosine.extend(values.tolist())
            active.extend(count.tolist())
            for row, used in zip(ix.tolist(), mask.tolist(), strict=True):
                seen, phrases = set(), set()
                repeats, duplicate = False, False
                for index, use in zip(row, used, strict=True):
                    if use:
                        words = tokens(index)
                        if words:
                            repeats |= bool(seen.intersection(words))
                            duplicate |= words in phrases
                            seen.update(words)
                            phrases.add(words)
                repeated.append(repeats)
                duplicates.append(duplicate)

        value = np.asarray(cosine)
        assert np.isfinite(value).any()
        vectors[(layer, side, method, k)] = {"cosine": cosine, "active": active,
                                            "repeated_word": repeated, "duplicate_token_set": duplicates}
        rows.append({
            "figure": a["figure"], "layer": layer, "side": side, "method": method, "k": k,
            "n_vectors": len(active), "n_measurable": int(np.isfinite(value).sum()),
            "coherence_cosine": float(np.nanmean(value)), "fidelity": float(a["local_value"]),
            "paper_coherence": float(a["coherence"]) if a["coherence"] else None,
            "mean_positive_concepts": float(np.mean(active)),
            "repeated_word_fraction": float(np.mean(repeated)), "duplicate_token_set_fraction": float(np.mean(duplicates)),
            "code_sha256": sha256(source),
        })
        if len(rows) % 16 == 0:
            print(f"Coherence grid {len(rows)}/{len(grid)}", flush=True)
    pilot, summary = analyze_pilot(vectors)
    complete_grid = [r for r in rows if r["paper_coherence"] is not None]
    summary["n_configurations"] = len(rows)
    summary["grid_spearman_cosine_vs_paper"] = rho([r["coherence_cosine"] for r in complete_grid],
                                                  [r["paper_coherence"] for r in complete_grid])
    summary["dictionary_tensor_sha256"] = sha256(model_data / "dictionaries/conceptnet.pt")
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "coherence-grid.csv", rows)
    write_csv(OUT / "coherence-pilot.csv", pilot)
    with (OUT / "coherence-vectors.pt").open("xb") as file:
        torch.save(vectors, file)
    with (OUT / "coherence-summary.json").open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)
        file.write("\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
