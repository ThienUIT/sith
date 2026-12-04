"""Recompute residual-stream fidelity using the current SITH algorithms."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from offline_run import REPO, RUN, write_result
from paths import CODES, DATA_ROOT
from sith import create_model, linalg
from sith.modeling import MultiheadAttentionWithOV, replace_attn
from sith.sdl import coherent_orthogonal_matching_pursuit, orthogonal_matching_pursuit


MODEL = "ViT-L-14"
PRETRAINED = "laion2b_s32b_b82k"
MODEL_DATA = DATA_ROOT / "models" / MODEL / PRETRAINED
CODE_DIR = CODES


def get_codes(x, dictionary, method, budgets):
    if method == "topk":
        candidates = (x @ dictionary.T).topk(max(budgets), dim=-1).indices
        return {
            k: (linalg.lstsq(dictionary[candidates[:, :k]].transpose(1, 2), x, positive=True),
                candidates[:, :k])
            for k in budgets
        }

    # Each iteration refits NNLS. Capture the fitted code at every requested K.
    omp = method == "omp"
    pursuit = orthogonal_matching_pursuit if omp else coherent_orthogonal_matching_pursuit
    options = {} if omp else {"coh": float(method.split("-")[1])}
    namespace = pursuit.__globals__
    original = namespace["_lstsq"]
    snapshots = {}

    def observe(*args, num_selected, **kwargs):
        fitted = original(*args, num_selected=num_selected, **kwargs)
        if num_selected in budgets:
            scores, indices = fitted.topk(num_selected, dim=-1)
            snapshots[num_selected] = (scores, indices)
        return fitted

    namespace["_lstsq"] = observe
    try:
        pursuit(x, dictionary, max_sparsity=max(budgets), positive=True, **options)
    finally:
        namespace["_lstsq"] = original
    return snapshots


def reconstruction(scores, indices, dictionary, mean, inverse):
    multimodal = (dictionary[indices] * scores[..., None]).sum(dim=-2)
    image_cone = F.normalize(F.normalize(multimodal, dim=-1) + mean, dim=-1)
    return F.normalize(image_cone @ inverse, dim=-1)


def collect(layer, side, method, budgets, args, singular, x, dictionary, mean, inverse):
    by_budget = {k: [] for k in budgets}
    for batch in tqdm(x.split(args.batch_size), desc=f"{args.dictionary} L{layer} {side} {method}"):
        for k, (scores, indices) in get_codes(batch, dictionary, method, budgets).items():
            by_budget[k].append((scores.cpu(), indices.cpu()))

    outcomes = []
    for k, batches in by_budget.items():
        scores = torch.cat([batch[0] for batch in batches]).to(x.device)
        indices = torch.cat([batch[1] for batch in batches]).to(x.device)
        assert scores.shape == indices.shape == (1024, k)
        assert torch.isfinite(scores).all() and scores.any(dim=1).all()
        restored = torch.cat([
            reconstruction(a, b, dictionary, mean, inverse)
            for a, b in zip(scores.split(128), indices.split(128), strict=True)
        ]).reshape_as(singular)
        cosine = F.cosine_similarity(singular, restored, dim=-1)
        result = {"dictionary": args.dictionary, "layer": layer, "side": side,
                  "method": method, "k": k, "n": cosine.numel(),
                  "mean": cosine.mean().item(), "per_head": cosine.mean(-1).tolist()}
        name = f"layer-{layer}_{side}_foldln_{args.dictionary}_{method}_sparsity-{k}"
        torch.save({"scores": scores.reshape(16, 64, k).cpu(),
                    "indices": indices.reshape(16, 64, k).cpu()}, CODE_DIR / f"{name}.pt")
        torch.save(restored.cpu(), CODE_DIR / f"{name}-reconstructed.pt")
        outcomes.append(result)
    write_result(f"fidelity-{args.dictionary}-{layer}-{side}-{method}.json", outcomes)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dictionary", default="conceptnet")
    parser.add_argument("--layer", type=int, nargs="+", default=[23])
    parser.add_argument("--side", choices=("left", "right"), default="right")
    parser.add_argument("--method", nargs="+")
    parser.add_argument("--sparsity", type=int, nargs="+", default=[5, 10, 20, 50])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--solver", choices=("auto", "repo", "local"), default="auto")
    parser.add_argument("--dictionary-limit", type=int, help="Limit the dictionary for integration checks only.")
    args = parser.parse_args()
    if args.method is None:
        args.method = ["comp-0.3", "comp-0.4", "omp", "topk"]
        if 23 in args.layer:
            args.method.insert(1, "comp-0.2")
    solver_validation = RUN / "solver-validation.json"
    if args.solver == "auto":
        args.solver = "local" if solver_validation.exists() else "repo"
    if args.solver == "local":
        from local_nnls import batched_nnls

        linalg._batched_nnls = batched_nnls
    CODE_DIR.mkdir(exist_ok=True)
    clip = create_model(MODEL, PRETRAINED)
    model = clip.image_encoder.eval().to("cuda")
    del clip
    replace_attn(model, MultiheadAttentionWithOV, fold_ln=True, center_weights=True,
                 layer_indices=args.layer)
    dictionary = torch.load(MODEL_DATA / "dictionaries" / f"{args.dictionary}.pt", map_location="cpu", mmap=True)
    if args.dictionary_limit is not None:
        if args.dictionary_limit < max(args.sparsity):
            parser.error("--dictionary-limit must be at least the largest requested sparsity")
        dictionary = dictionary[:args.dictionary_limit]
    dictionary = F.normalize(dictionary, dim=-1)
    dictionary.sub_(dictionary.mean(dim=0))
    dictionary = F.normalize(dictionary, dim=-1).to("cuda")
    mean = torch.load(MODEL_DATA / "image_mean.pt", map_location="cuda")
    inverse = torch.linalg.pinv(model.proj.weight.T)
    print(f"{args}; dictionary shape {tuple(dictionary.shape)}; FP32 {torch.get_float32_matmul_precision()}")

    for layer in args.layer:
        attention = model.transformer.resblocks[layer].attn
        u, _, vh = linalg.svd(attention.get_vo_matrix(), topk=64)
        singular = u.transpose(-2, -1) if args.side == "left" else vh
        x = singular.flatten(0, 1)
        x = F.normalize(F.normalize(model.proj(model.ln_post(x)), dim=-1) - mean, dim=-1)
        for method in args.method:
            collect(layer, args.side, method, args.sparsity, args, singular, x, dictionary, mean, inverse)


if __name__ == "__main__":
    main()
