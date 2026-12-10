"""Evaluate and visualize a trained EdgeEmbedder.

Usage: PYTHONPATH=. python scripts/evaluate_embedder.py CHECKPOINT [--data DIR] [--out DIR] [--puzzles N] [--square]

Val puzzles use the fixed grid from interlock/puzzle_config.py (10 x 10 on 400 px images = 40 px cells), the
only cell size the embedder takes. metrics.json in --out holds every number printed.

--square evaluates on square-cut val puzzles: pure visual continuity, no shape mask (all sides are FLAT).
Without it, val puzzles are jigsaw-cut and the shape mask is applied.

Prints neighbor-retrieval metrics on shuffled val puzzles (with and without the shape mask) next to two
baselines, then end-to-end solver accuracy, and writes these figures to --out:
  1_training.png       loss / train top-1 per epoch (from the checkpoint's log)
  2_topk.png           top-k neighbor accuracy: embedder vs. pixel-seam baseline vs. shape-only chance
  3_scores.png         score of the true partner vs. the best wrong candidate, per side
  4_retrieval_*.png    query sides with their top-5 candidates drawn as seams (green = true partner)
  5_heatmap.png        "right" score matrix in grid order: a clean off-diagonal means it works
  6_solved_*.png       original vs. solver output with embedder scores (red = wrong slot)
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from interlock.data_collection.cutting import PAD
from interlock.data_collection.dataset import PROCESSED_DIR, PuzzleDataset, load_manifest
from interlock.data_collection.pairs import DIRECTIONS, RELATIONS, can_fit, neighbor_ids, opposite, side_types
from interlock.models.edge_comparator import neighbor_ranks
from interlock.models.edge_embedder import (
    STRIP_INSIDE,
    edge_partners,
    edge_strips,
    embed_pieces,
    embedding_score_matrix,
    check_standard_format,
    load_embedder,
)
from interlock.models.embedder_eval import check_input_shape
from interlock.solver.updaters import assemble, placement_metrics, shuffle_puzzle, solve

BLUE, ORANGE, GRAY, GREEN, RED = "#257de0", "#f47230", "#9c9c9c", "#008a17", "#d13030"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "font.size": 10})


# ------------------------------------------------------------------ helpers


def seam_composite(strip_a: np.ndarray, strip_b: np.ndarray) -> np.ndarray:
    """(B, 2 * STRIP_INSIDE, 3) image of side a with side b placed against it (b turned 180 degrees).

    Columns are seam offsets -STRIP_INSIDE .. STRIP_INSIDE - 1. Black = neither piece (a gap)."""
    width = 2 * STRIP_INSIDE
    canvas = np.zeros((strip_a.shape[1], width, 3), np.uint8)
    # strip column c of b turned 180 degrees sits at seam offset c - PAD; of a at offset c - STRIP_INSIDE
    for strip, shift in ((strip_b[:, ::-1, ::-1], STRIP_INSIDE - PAD), (strip_a, 0)):
        cols = np.arange(strip.shape[2])
        keep = (cols + shift >= 0) & (cols + shift < width)
        rgb = strip[:3][:, :, cols[keep]].transpose(1, 2, 0)
        inside = strip[3][:, cols[keep]] > 0
        target = cols[keep] + shift
        canvas[:, target] = np.where(inside[..., None], rgb, canvas[:, target])
    return canvas


def pixel_baseline(pieces: np.ndarray, masks: np.ndarray, band: int = 3, shape_mask: bool = True) -> np.ndarray:
    """(4, N, N) scores from raw pixels: minus the mean color jump between neighboring columns across
    the seam composite (gaps count as jumps to black). A no-learning reference point."""
    strips = edge_strips(pieces, masks).astype(np.float32)  # (N, 4, 4, B, W)
    n = len(pieces)
    rows = slice(PAD, strips.shape[3] - PAD)
    off = np.arange(-band, band)
    types = side_types(masks)
    logits = np.full((4, n, n), -np.inf, np.float32)
    for r in range(4):
        a = strips[:, r][:, :, rows][..., off + STRIP_INSIDE]  # (N, 4, H, 2band)
        b = strips[:, opposite(r)][:, :, ::-1, ::-1][:, :, rows][..., off + PAD]
        ma = a[:, None, 3:4] > 0
        comp = np.where(ma, a[:, None, :3], b[None, :, :3])  # (N, N, 3, H, 2band)
        jump = np.abs(np.diff(comp, axis=-1)).mean(axis=(2, 3, 4))
        scores = -jump
        if shape_mask:
            scores[~can_fit(types, r)] = -np.inf
        np.fill_diagonal(scores, -np.inf)
        logits[r] = scores
    return logits


@torch.no_grad()
def embedding_score_matrix_rgb_only(model, pieces, masks):
    """Like embedding_score_matrix(shape_mask=False) but the mask channel is all 255 (no outline)."""
    strips = torch.from_numpy(edge_strips(pieces, masks)).flatten(0, 1)
    strips[:, 3] = 255
    model.eval()
    emb = model(strips).view(len(pieces), 4, -1)
    logits = np.empty((4, len(pieces), len(pieces)), np.float32)
    for r in range(4):
        s = model.pair_scores(emb[:, r], emb[:, opposite(r)]).numpy()
        np.fill_diagonal(s, -np.inf)
        logits[r] = s
    return logits


def ranks_all(logits: np.ndarray, positions: np.ndarray) -> np.ndarray:
    return np.concatenate(list(neighbor_ranks(logits, positions).values()))


def summarize(ranks: np.ndarray) -> dict:
    return {"top1": float(np.mean(ranks == 1)), "top5": float(np.mean(ranks <= 5)),
            "mrr": float(np.mean(1 / ranks)), "mean_rank": float(ranks.mean())}


# ------------------------------------------------------------------ main


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--data", default=str(PROCESSED_DIR))
    parser.add_argument("--out", default="eval_out")
    parser.add_argument("--puzzles", type=int, default=None)
    parser.add_argument("--solve", type=int, default=6, help="puzzles to run the full solver on")
    parser.add_argument("--square", action="store_true", help="evaluate on square-cut puzzles")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = load_embedder(args.checkpoint)
    check_standard_format(model)  # old checkpoints and config edits made after training fail here
    rows = load_manifest("val", args.data)
    puzzles = PuzzleDataset(rows, args.data, square=args.square)
    use_shape = not args.square
    count = len(puzzles) if args.puzzles is None else min(args.puzzles, len(puzzles))
    if count == 0:
        raise SystemExit(f"no val rows in {args.data}/manifest.csv")
    check_input_shape(model, *puzzles[0][:2])  # clear error for a wrong cell size or an old checkpoint
    rng = np.random.default_rng(0)

    results = {k: [] for k in ("embed_mask", "embed_nomask", "embed_shape_only", "embed_rgb_only", "pixel", "chance")}
    kinds = []
    pos_scores, neg_scores = [], []
    solve_metrics, solved_examples = [], []
    for index in range(count):
        pieces, masks, positions = shuffle_puzzle(*puzzles[index], rng)
        kind = "texture" if "tex" in rows[index]["path"] else "photo"
        types = side_types(masks)

        logits = embedding_score_matrix(model, pieces, masks, shape_mask=use_shape)
        r = ranks_all(logits, positions)
        results["embed_mask"].append(r)
        results["embed_nomask"].append(ranks_all(embedding_score_matrix(model, pieces, masks, False), positions))
        # ablations: what is the model relying on?
        # shape only = RGB zeroed, masks kept; rgb only = every pixel of the box marked as "piece" so the mask
        # carries no outline (outside-piece RGB is still 0, so some outline leaks; treat as a lower bound)
        results["embed_shape_only"].append(
            ranks_all(embedding_score_matrix(model, np.zeros_like(pieces), masks, shape_mask=False), positions))
        results["embed_rgb_only"].append(ranks_all(
            embedding_score_matrix_rgb_only(model, pieces, masks), positions))
        results["pixel"].append(ranks_all(pixel_baseline(pieces, masks, shape_mask=use_shape), positions))
        # chance given the shape mask: expected rank of the true piece among shape-compatible candidates
        chance = []
        for direction in DIRECTIONS:
            rel = RELATIONS.index(direction)
            fits = can_fit(types, rel) if use_shape else ~np.eye(len(pieces), dtype=bool)
            chance += [(fits[i].sum() + 1) / 2 for i in neighbor_ids(positions, rel)]
        results["chance"].append(np.array(chance))
        kinds += [kind] * len(r)

        for direction in DIRECTIONS:
            rel = RELATIONS.index(direction)
            for i, j in neighbor_ids(positions, rel).items():
                row = logits[rel, i].copy()
                pos_scores.append(row[j])
                row[j] = -np.inf
                neg_scores.append(row.max())

        if index < args.solve:
            final = solve(logits, types)[-1]
            m = placement_metrics(final.grid, positions)
            solve_metrics.append({**m, "kind": kind})
            solved_examples.append((pieces, masks, positions, final.grid, m))

    kinds = np.array(kinds)
    report = {}
    print(f"\nNeighbor retrieval on {count} shuffled val puzzles (right + below, {len(kinds)} seams)")
    print(f"{'scorer':<28}{'subset':<9}{'top1':>7}{'top5':>7}{'MRR':>7}{'mean rank':>11}")
    names = {"embed_mask": "embedder + shape mask" if use_shape else "embedder", "embed_nomask": "embedder, no shape mask",
             "embed_shape_only": "embedder, RGB zeroed", "embed_rgb_only": "embedder, mask blanked",
             "pixel": "pixel-seam baseline", "chance": "shape mask only (chance)" if use_shape else "chance"}
    for key, ranks in results.items():
        ranks = np.concatenate(ranks)
        for subset in ("all", "photo", "texture"):
            sel = ranks if subset == "all" else ranks[kinds == subset]
            if not len(sel):
                continue
            s = summarize(sel) if key != "chance" else {"top1": np.mean(1 / (2 * sel - 1)), "top5": np.nan,
                                                         "mrr": np.nan, "mean_rank": sel.mean()}
            report[f"{key}/{subset}"] = s
            print(f"{names[key]:<28}{subset:<9}{s['top1']:7.3f}{s['top5']:7.3f}{s['mrr']:7.3f}{s['mean_rank']:11.2f}")

    if solve_metrics:
        print(f"\nFull solver (updaters.solve) on {len(solve_metrics)} puzzles with embedder scores")
        for m in solve_metrics:
            print(f"  {m['kind']:<8} direct {m['direct']:.2f}  neighbors {m['neighbors']:.2f}  perfect {m['perfect']:.0f}")
    (out / "metrics.json").write_text(json.dumps(report, indent=2))

    # ---- 1 training curves
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "log" in ckpt:
        log = json.loads(ckpt["log"])
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
        ep = [e["epoch"] + 1 for e in log]
        axes[0].plot(ep, [e["loss"] for e in log], color=BLUE, lw=2, marker="o", ms=5)
        loss_name = {"triplet": "triplet", "infonce": "InfoNCE"}.get(str(ckpt.get("loss_name", "")), "")
        axes[0].set(title=f"Training loss ({loss_name})" if loss_name else "Training loss", xlabel="epoch")
        axes[1].plot(ep, [e["acc"] for e in log], color=BLUE, lw=2, marker="o", ms=5,
                     label="train top-1 (all 4N sides as candidates)")
        if all("val_top1" in e for e in log):
            axes[1].plot(ep, [e["val_top1"] for e in log], color=ORANGE, lw=2, marker="o", ms=5,
                         label="val top-1 (neighbor retrieval)")
        axes[1].set(title="Top-1 accuracy", xlabel="epoch", ylim=(0, 1))
        axes[1].legend(frameon=False, fontsize=8)
        fig.tight_layout(), fig.savefig(out / "1_training.png", dpi=130), plt.close(fig)

    # ---- 2 top-k curves
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ks = np.arange(1, 21)
    for key, color, label in [("embed_mask", BLUE, "Embedder" + (" + shape mask" if use_shape else "")),
                              ("embed_shape_only", "#00b894", "Embedder, RGB zeroed (outline only)"),
                              ("pixel", ORANGE, "Pixel-seam baseline")]:
        ranks = np.concatenate(results[key])
        ax.plot(ks, [(ranks <= k).mean() for k in ks], color=color, lw=2, label=label)
    ch = np.concatenate(results["chance"])
    ax.plot(ks, [np.mean(np.minimum(k / (2 * ch - 1), 1)) for k in ks], color=GRAY, lw=2, ls="--",
            label="Shape mask only (chance)" if use_shape else "Chance")
    ax.set(xlabel="k", ylabel="true neighbor in top k", ylim=(0, 1.02), xticks=[1, 5, 10, 15, 20],
           title="Neighbor retrieval on val puzzles")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(), fig.savefig(out / "2_topk.png", dpi=130), plt.close(fig)

    # ---- 3 score margins
    pos, neg = np.array(pos_scores), np.array(neg_scores)
    fig, ax = plt.subplots(figsize=(5, 4.4))
    correct = pos > neg
    ax.scatter(neg[correct], pos[correct], s=9, color=BLUE, alpha=0.5, label=f"true partner wins ({correct.mean():.0%})")
    ax.scatter(neg[~correct], pos[~correct], s=12, color=ORANGE, alpha=0.8, label="a wrong side wins")
    lo, hi = np.percentile(np.r_[pos, neg], [0.5, 100])
    ax.plot([lo, hi], [lo, hi], color=GRAY, lw=1)
    ax.set(xlabel="best wrong candidate's logit", ylabel="true partner's logit",
           title="Per-seam margin (above the line = correct)")
    ax.legend(frameon=True, loc="lower right", fontsize=8)
    fig.tight_layout(), fig.savefig(out / "3_scores.png", dpi=130), plt.close(fig)

    # ---- 4 retrieval examples, 5 heatmap: use the first photo puzzle in grid order
    photo = next((i for i in range(count) if "tex" not in rows[i]["path"]), 0)
    pieces, masks, positions = puzzles[photo]  # grid order: piece id = y * 10 + x
    logits = embedding_score_matrix(model, pieces, masks, shape_mask=use_shape)
    strips = edge_strips(pieces, masks)
    queries = [(44, 0), (45, 1), (12, 0), (77, 1), (31, 0), (63, 1)]
    for page in range(2):
        fig, axes = plt.subplots(3, 6, figsize=(9, 7.2))
        for row, (i, rel) in enumerate(queries[page * 3:page * 3 + 3]):
            truth = neighbor_ids(positions, rel)[i]
            order = np.argsort(-logits[rel, i])[:5]
            axes[row, 0].imshow(seam_composite(strips[i, rel], strips[truth, opposite(rel)]))
            axes[row, 0].set_title(f"piece {i} {RELATIONS[rel]}\n(ground truth)", fontsize=8)
            for col, j in enumerate(order, start=1):
                ax = axes[row, col]
                ax.imshow(seam_composite(strips[i, rel], strips[j, opposite(rel)]))
                ok = j == truth
                ax.set_title(f"#{col}  {logits[rel, i, j]:.1f}" + ("  ✓" if ok else ""), fontsize=8,
                             color=GREEN if ok else "black")
                for s in ax.spines.values():
                    s.set_visible(True), s.set_color(GREEN if ok else "#cccccc"), s.set_linewidth(3 if ok else 1)
        for ax in axes.flat:
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            ax.axvline(STRIP_INSIDE - 0.5, color="white", lw=0.5, alpha=0.6)
        fig.suptitle("Top-5 candidates per query side (seam at the thin line; black = gap)", fontsize=10)
        fig.tight_layout(), fig.savefig(out / f"4_retrieval_{page + 1}.png", dpi=130), plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 5))
    heat = logits[0].copy()
    finite = np.isfinite(heat)
    heat[~finite] = np.nan
    im = ax.imshow(heat, cmap="Blues", interpolation="nearest")
    ax.set(title='"right" logits, pieces in grid order\n(truth: j = i + 1 within a row)',
           xlabel="candidate j", ylabel="piece i")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="logit" + (" (blank = shapes can't fit)" if use_shape else ""))
    fig.tight_layout(), fig.savefig(out / "5_heatmap.png", dpi=130), plt.close(fig)

    # ---- 6 solved puzzles
    for k, (pieces, masks, positions, grid, m) in enumerate(solved_examples[:4]):
        from interlock.solver.updaters import true_grid
        truth = true_grid(positions)
        fig, axes = plt.subplots(1, 2, figsize=(8, 4.3))
        axes[0].imshow(assemble(pieces, masks, truth)), axes[0].set_title("original")
        axes[1].imshow(assemble(pieces, masks, grid))
        axes[1].set_title(f"solved: {m['direct']:.0%} slots right, {m['neighbors']:.0%} neighbors right")
        cell = pieces.shape[1] - 2 * PAD
        for y, x in zip(*np.nonzero(grid != truth)):
            axes[1].add_patch(plt.Rectangle((x * cell, y * cell), cell, cell, fill=False, ec=RED, lw=1.2))
        for ax in axes:
            ax.axis("off")
        fig.tight_layout(), fig.savefig(out / f"6_solved_{k + 1}.png", dpi=110), plt.close(fig)
    print(f"\nfigures written to {out}/")


if __name__ == "__main__":
    main()