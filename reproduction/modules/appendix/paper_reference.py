"""Read numerical curve positions directly from the supplied PDF's vector artwork."""

import csv
from pathlib import Path
from paths import DATA_ROOT, REPO, RUN, TOOLS

from pypdf import PdfReader
from pypdf.generic import ContentStream


import os
PDF = Path(os.environ.get("SITH_PAPER_PDF", DATA_ROOT / "paper.pdf")).resolve()
BUDGETS = (5, 10, 20, 50)
METHODS = {
    (2, 185, 69): "topk", (255, 44, 0): "omp", (10, 93, 165): "comp-0.2",
    (34, 145, 242): "comp-0.3", (129, 192, 247): "comp-0.4",
}
POOLS = {(12, 93, 165): "efros", (0, 185, 69): "laion",
         (255, 149, 0): "wordnet", (255, 44, 0): "conceptnet"}
FIELDS = ("figure", "pdf_page", "dataset", "dictionary", "layer", "side", "method",
          "k", "fidelity", "coherence", "accuracy_pct")


def lines(reader, page, name):
    form = reader.pages[page - 1]["/Resources"]["/XObject"][name]
    color = ()
    points = []
    for values, op in ContentStream(form, reader).operations:
        if op in (b"RG", b"G"):
            color = tuple(round(float(v) * 255) for v in values)
        elif op == b"m":
            points = [tuple(map(float, values))]
        elif op == b"l":
            points.append(tuple(map(float, values)))
        elif op in (b"c", b"h", b"re", b"f", b"B", b"n"):
            points = []
        elif op == b"S":
            if len(points) in (2, 4):
                yield color, points
            points = []


def scatter_figure(reader, number, page, form, panels, side, x0, x_span, y0, y_value, y_step):
    for color, points in lines(reader, page, form):
        if len(points) != 4 or color not in METHODS:
            continue
        panel = min(range(len(panels)), key=lambda i: abs(points[0][0] - (x0 + i * 428.4 + x_span / 2)))
        for k, (x, y) in zip(BUDGETS, points, strict=True):
            yield {
                "figure": number, "pdf_page": page, "layer": panels[panel], "side": side,
                "dictionary": "conceptnet", "method": METHODS[color], "k": k,
                "fidelity": round(y_value + (y - y0) / y_step * .1, 6),
                "coherence": round(1 + 4 * (x - x0 - panel * 428.4) / x_span, 6),
            }


def classification_figure(reader):
    panels = (
        ("imagenet", 69.579412, 68, 27.704274, 1),
        ("flowers", 90.735947, 66, 34.001788, 2),
        ("pets", 99.772403, 86, 47.340636, 2),
        ("cars", 64.842986, 30, 32.571674, 10),
    )
    for color, points in lines(reader, 6, "/Im9"):
        if len(points) == 4 and color in METHODS:
            method, budgets = METHODS[color], BUDGETS
        elif len(points) == 2 and abs(points[1][0] - points[0][0] - 218.518931) < 0.01:
            method = {(127,): "baseline", (255, 149, 0): "zero"}.get(color)
            if method is None:
                continue
            points, budgets = points[:1], ("",)
        else:
            continue
        index = round((points[0][0] - 48.655122) / 285.3)
        dataset, y0, minimum, delta, step = panels[index]
        for k, (_, y) in zip(budgets, points, strict=True):
            yield {"figure": 4, "pdf_page": 6, "dataset": dataset, "layer": 23,
                   "side": "right", "dictionary": "conceptnet", "method": method, "k": k,
                   "accuracy_pct": round(minimum + (y - y0) / delta * step, 4)}


def dictionary_figure(reader):
    for color, points in lines(reader, 18, "/Im14"):
        if len(points) != 4 or color not in POOLS:
            continue
        panel = round((points[0][0] - 54.864107) / 344.365995)
        for k, (_, y) in zip(BUDGETS, points, strict=True):
            yield {"figure": 9, "pdf_page": 18, "layer": "20-23", "side": "right",
                   "dictionary": POOLS[color], "method": ("topk", "omp", "comp-0.3")[panel],
                   "k": k, "fidelity": round(.1 + (y - 69.660036) / 57.496959 * .1, 6)}


def main():
    reader = PdfReader(PDF)
    data = [
        *scatter_figure(reader, 3, 5, "/Im4", (23,), "right", 39.702017, 379.44,
                        46.524707, .2, 38.381538),
        *classification_figure(reader),
        *dictionary_figure(reader),
        *scatter_figure(reader, 10, 19, "/Im15", (20, 21, 22), "right", 39.702017,
                        373.395927, 90.411796, .1, 44.603103),
        *scatter_figure(reader, 11, 20, "/Im16", (23,), "left", 39.702017, 379.44,
                        35.010245, .1, 38.381538),
    ]
    counts = [sum(item["figure"] == key for item in data) for key in (3, 4, 9, 10, 11)]
    assert counts == [20, 88, 48, 48, 20], counts
    with (RUN / "paper-plot-values.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    main()
