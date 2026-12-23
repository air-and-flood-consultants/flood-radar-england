"""Train and test every method, leaving one whole flood and its ground out each time, then train the final U-Net on all of them.

    python scripts/train.py --raw <folder>

Needs the pictures from fetch_scenes.py, and PyTorch. Takes about 25 minutes on a laptop with a graphics chip. Writes the score of each method on each place to
<folder>/flood/scores.json, the predicted chance of water to <folder>/flood/unseen/, and the final network to data/network.npz.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flood_radar.model import Network, by_tiles, otsu, smooth, stack  # noqa: E402


def load(path, work):
    """One place, ready to use. The six layers go to disk and are read from there as needed, so nine places fit on a small laptop."""
    z = np.load(path)
    get = lambda k, s: np.where(z[k] == -32768, np.nan, z[k] / s).astype(np.float32)  # noqa: E731
    now, usual = get("now", 100), get("usual", 100)
    green, red, nir, swir = get("bands", 10_000)
    wet = (green - swir) / (green + swir)
    kind, land = z["kind"], z["land"]
    # plants, bare ground and water. The next class, "unclassified", is left out: it is often cloud shadow, which looks like water
    clear = np.isin(kind, (4, 5, 6)) & np.isfinite(now[0]) & np.isfinite(usual[0]) & np.isfinite(wet)
    d = dict(name=path.stem, flood=str(z["flood"]), box=tuple(z["box"]), vv=smooth(now[0], 5).astype(np.float16), vv_usual=smooth(usual[0], 5).astype(np.float16))
    d["scored"] = clear & (land != 80) & (land != 50)  # clear sky, not a river or lake, not built up
    d["water"] = (wet > 0.2) & (swir < 0.08) & (nir < 0.2)
    d["unsure"] = ~d["water"] & (wet > -0.1)
    x = stack(now, usual, z["height"].astype(np.float32) / 10)
    np.save(work / f"{path.stem}_x.npy", x.astype(np.float16))
    np.save(work / f"{path.stem}_f.npy", np.stack([smooth(x[i], s) for s in (3, 5, 11) for i in range(4)]).astype(np.float16))
    d["x"], d["f"] = (np.load(work / f"{path.stem}_{k}.npy", mmap_mode="r") for k in "xf")
    return d


def score(guess, d, strict=False):
    """Hits, false alarms and misses in cells. Cells where the optical picture is unsure count as dry when strict, else are left out."""
    m = d["scored"] & (np.ones_like(d["unsure"]) if strict else ~d["unsure"])
    return [int((guess & d["water"] & m).sum()), int((guess & ~d["water"] & m).sum()), int((~guess & d["water"] & m).sum())]


def without(p, test):
    """The same place with the ground of the test places blanked out, so a method never learns from the ground it is tested on."""
    (x0, _, _, y1), keep = p["box"], np.ones_like(p["scored"])
    for x2, y2, x3, y3 in (q["box"] for q in test):
        rows, cols = (max(0, (y1 - v) // 20) for v in (y3, y2)), (max(0, (v - x0) // 20) for v in (x2, x3))
        keep[slice(*rows), slice(*cols)] = False
    return p | {"scored": p["scored"] & keep}


def grade(c):
    h, f, m = map(float, c)
    return dict(overlap=h / max(h + f + m, 1), right=h / max(h + f, 1), found=h / max(h + m, 1))


def net():
    import torch.nn as nn
    import torch

    def block(a, b):
        return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(), nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())

    class UNet(nn.Module):
        def __init__(self, wide=(16, 32, 64, 96), n=6):
            super().__init__()
            self.down = nn.ModuleList(block(a, b) for a, b in zip((n, *wide[:-1]), wide))
            self.up = nn.ModuleList(block(a + b, b) for a, b in zip(wide[:0:-1], wide[-2::-1]))
            self.last = nn.Conv2d(wide[0], 1, 1)

        def forward(self, x):
            keep = []
            for i, b in enumerate(self.down):
                x = b(x if i == 0 else nn.functional.max_pool2d(x, 2))
                keep.append(x)
            for b, k in zip(self.up, keep[-2::-1]):
                x = b(torch.cat([nn.functional.interpolate(x, scale_factor=2, mode="nearest"), k], 1))
            return self.last(x)[:, 0]

    return UNet()


def fit(places, steps, seed=0, size=128, batch=16):
    """Train one U-Net on patches, half of them centred on flood water, equal numbers from each flood."""
    import torch

    rng, dev = np.random.default_rng(seed), "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    m = net().to(dev)
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, steps, pct_start=0.15)
    floods = sorted({p["flood"] for p in places})
    wet = {p["name"]: np.flatnonzero(p["water"] & p["scored"]) for p in places}
    group = {f: [p for p in places if p["flood"] == f] for f in floods}
    for step in range(steps):
        xs, ys, ws = [], [], []
        for i in range(batch):
            g = group[floods[rng.integers(len(floods))]]
            weight = np.array([len(wet[p["name"]]) for p in g], float) ** 0.5
            p = g[rng.choice(len(g), p=weight / weight.sum())]
            rows, cols = p["water"].shape
            if i % 2:
                r, c = divmod(int(rng.choice(wet[p["name"]])), cols)
                r, c = r - rng.integers(size), c - rng.integers(size)
            else:
                r, c = rng.integers(rows - size), rng.integers(cols - size)
            r, c = int(np.clip(r, 0, rows - size)), int(np.clip(c, 0, cols - size))
            cut = np.s_[r : r + size, c : c + size]
            x, y, w = p["x"][(slice(None), *cut)].astype(np.float32), p["water"][cut], (p["scored"] & ~p["unsure"])[cut]
            x = x + np.array([*rng.normal(0, 0.15, 2), 0, 0, 0, 0], np.float32)[:, None, None]
            k, flip = rng.integers(4), rng.integers(2)
            x, y, w = (np.rot90(v, k, (-2, -1)) for v in (x, y, w))
            if flip:
                x, y, w = x[..., ::-1], y[..., ::-1], w[..., ::-1]
            xs.append(x.copy()), ys.append(y.copy()), ws.append(w.copy())
        x, y, w = (torch.from_numpy(np.stack(v)).float().to(dev) for v in (xs, ys, ws))
        out = m(x)
        p = torch.sigmoid(out)
        entropy = (torch.nn.functional.binary_cross_entropy_with_logits(out, y, reduction="none") * w).sum() / w.sum()
        dice = 1 - (2 * (p * y * w).sum() + 1) / ((p * w).sum() + (y * w).sum() + 1)
        loss = entropy + dice
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
    return m.eval()


def guess(m, x):
    """The chance of water in every cell, worked out tile by tile."""
    import torch

    dev = next(m.parameters()).device

    def run(v):
        with torch.no_grad():
            return torch.sigmoid(m(torch.from_numpy(v[None]).to(dev)))[0].cpu().numpy()

    return by_tiles(run, x)


def save(m, cut, path):
    """Write the network as plain arrays, with each normalisation folded into the convolution before it."""
    import torch.nn as nn

    out = {"cut": cut}
    for side, blocks in (("d", m.down), ("u", m.up)):
        for i, b in enumerate(blocks):
            layers = [v for v in b if isinstance(v, (nn.Conv2d, nn.BatchNorm2d))]
            for j, (conv, norm) in enumerate(zip(layers[::2], layers[1::2])):
                g = (norm.weight / (norm.running_var + norm.eps).sqrt()).detach().cpu().numpy()
                out[f"{side}{i}{j}k"] = (conv.weight.detach().cpu().numpy() * g[:, None, None, None]).astype(np.float16)
                out[f"{side}{i}{j}b"] = (norm.bias.detach().cpu().numpy() - norm.running_mean.cpu().numpy() * g).astype(np.float32)
    out["lk"], out["lb"] = m.last.weight.detach().cpu().numpy().astype(np.float32), m.last.bias.detach().cpu().numpy()
    np.savez_compressed(path, **out)


def cells(p, pick):
    """What the boosted trees look at in the chosen cells: the six layers, and the radar averaged over 60, 100 and 220 metres."""
    return np.concatenate([np.stack([v.ravel()[pick] for v in p[k]]) for k in "xf"]).T.astype(np.float32)


def trees_guess(model, p, pick=None):
    """The trees' chance of water, in every cell or in the chosen ones."""
    if pick is not None:
        return model.predict_proba(cells(p, pick))[:, 1].astype(np.float32)
    n = p["water"].size
    return np.concatenate([model.predict_proba(cells(p, slice(i, i + 500_000)))[:, 1] for i in range(0, n, 500_000)]).reshape(p["water"].shape).astype(np.float32)


def rules(p, settings):
    """Every rule's hits, false alarms and misses on one place, counted once from a table instead of drawing 160 maps."""
    m = p["scored"] & ~p["unsure"]
    v, drop, w = p["vv"][m].astype(np.float32), (p["vv_usual"][m] - p["vv"][m]).astype(np.float32), p["water"][m]
    out = {}
    for d in sorted({s[1] for s in settings}):
        ok = drop > d
        wet, dry = np.sort(v[ok & w]), np.sort(v[ok & ~w])
        for b in sorted({s[0] for s in settings}):
            hit = int(np.searchsorted(wet, b))
            out[b, d] = [hit, int(np.searchsorted(dry, b)), int(w.sum()) - hit]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--resume", action="store_true", help="keep the floods already in scores.json")
    ap.add_argument("--trees-only", action="store_true", help="grow only the boosted trees that the exam and the later winter are scored against, with the published cut-offs; needs no PyTorch")
    a = ap.parse_args()
    out, work = a.raw / "flood/unseen", a.raw / "flood/work"
    out.mkdir(exist_ok=True), work.mkdir(exist_ok=True)
    if a.trees_only:
        m = json.loads((ROOT / "results/metrics.json").read_text())
        return rival(one_by_one(a.raw, work), {n: {"flood": m["places"][n]["flood"], "settings": s} for n, s in m["settings"].items()}, a.raw / "flood/trees.joblib")
    places = []
    for f in sorted((a.raw / "flood/scenes").glob("*.npz")):
        p = load(f, work)
        w = p["water"] & p["scored"]
        print(p["name"], p["flood"], f"scored {p['scored'].sum() * 4e-4:.0f} km2, flood water {w.sum() * 4e-4:.1f}, unsure {(p['unsure'] & p['scored']).sum() * 4e-4:.1f}", flush=True)
        places.append(p)
    settings = [(b, d) for b in np.arange(-20, -9.9, 0.5) for d in (-99, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5)]
    path = a.raw / "flood/scores.json"
    results = json.loads(path.read_text()) if path.exists() and a.resume else {}
    for flood in sorted({p["flood"] for p in places}):
        t0 = time.time()
        test, train = [p for p in places if p["flood"] == flood], [p for p in places if p["flood"] != flood]
        train = [q for q in (without(p, test) for p in train) if (q["water"] & q["scored"]).sum() > 500]
        if all(p["name"] in results for p in test):
            continue
        table, best = {q["name"]: rules(q, settings) for q in train}, {}
        for kind, opts in (("threshold", [s for s in settings if s[1] == -99]), ("before and after", [s for s in settings if s[1] > 0])):
            floods = {q["flood"] for q in train}
            # the setting with the best average overlap across the other floods, each flood counting once
            best[kind] = max(opts, key=lambda s: np.mean([grade(np.sum([table[q["name"]][s] for q in train if q["flood"] == f], 0))["overlap"] for f in floods]))
        rng = np.random.default_rng(0)
        trees = grow(train, rng)
        some = {q["name"]: rng.choice(np.flatnonzero(q["scored"]), 300_000) for q in train}  # enough cells to pick a cut-off from
        cut_t = pick_cut([score_at(trees_guess(trees, q, some[q["name"]]), q, some[q["name"]]) for q in train], train)
        print(flood, "rules and trees", f"{time.time() - t0:.0f} s", flush=True)
        m = fit(train, a.steps)
        print(flood, "U-Net", f"{time.time() - t0:.0f} s", flush=True)
        cut_u = pick_cut([score_at(guess(m, q["x"]).ravel()[some[q["name"]]], q, some[q["name"]]) for q in train], train)
        for p in test:
            t, u = trees_guess(trees, p), guess(m, p["x"])
            np.save(out / f"{p['name']}.npy", (u * 250).astype(np.uint8))
            np.save(out / f"{p['name']}_trees.npy", (t * 250).astype(np.uint8))
            v, drop = p["vv"].astype(np.float32), (p["vv_usual"] - p["vv"]).astype(np.float32)
            (b1, _), (b2, d2) = best["threshold"], best["before and after"]
            maps = {"Otsu split": v < otsu(v), "threshold": v < b1, "before and after": (v < b2) & (drop > d2), "boosted trees": t > cut_t, "U-Net": u > cut_u}
            results[p["name"]] = dict(flood=flood, settings={"threshold": b1, "before and after": [b2, d2], "boosted trees": cut_t, "U-Net": cut_u}, scores={k: score(x, p) for k, x in maps.items()}, strict={k: score(x, p, True) for k, x in maps.items()})
            print(p["name"], {k: {n: round(x, 2) for n, x in grade(c).items()} for k, c in results[p["name"]]["scores"].items()}, results[p["name"]]["settings"], f"{time.time() - t0:.0f} s", flush=True)
        path.write_text(json.dumps(results, indent=1, default=float))
    final(places, a.steps, results, a.raw / "flood/trees.joblib")


def one_by_one(raw, work):
    """The nine places in the usual order, each cleared from the disk before the next is read."""
    for f in sorted((raw / "flood/scenes").glob("*.npz")):
        yield load(f, work)
        for k in "xf":
            (work / f"{f.stem}_{k}.npy").unlink()
        print(f.stem, "sampled", flush=True)


def rival(places, results, path):
    """Boosted trees trained on all five floods too, so that the exam compares like with like. Kept with the raw data, not shipped."""
    import joblib

    cuts = {r["flood"]: r["settings"]["boosted trees"] for r in results.values()}
    joblib.dump({"trees": grow(places, np.random.default_rng(1)), "cut": float(np.median(list(cuts.values())))}, path)


def final(places, steps, results, path_for_trees):
    """The network that ships: trained on all five floods. Its cut-off is the middle one of the five that the trial networks picked, each on its own training places."""
    m = fit(places, steps, seed=1)
    floods = {r["flood"]: r["settings"]["U-Net"] for r in results.values()}
    path = ROOT / "data/network.npz"
    path.parent.mkdir(exist_ok=True)
    save(m, round(float(np.median(list(floods.values()))), 2), path)
    x = np.asarray(places[0]["x"][:, 800:1312, 800:1312], np.float32)
    a, b = Network(path).chance(x), guess(m, x)
    rival(places, results, path_for_trees)
    print(f"saved {path.name}, {path.stat().st_size / 1e6:.1f} MB; plain numpy and PyTorch differ by at most {np.abs(a - b).max():.4f}", flush=True)


def grow(train, rng):
    """Boosted trees on a sample of cells from each place, with extra from the flood water."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    xs, ys = [], []
    for q in train:
        m, w = np.flatnonzero(q["scored"] & ~q["unsure"]), np.flatnonzero(q["scored"] & q["water"])
        pick = np.sort(np.concatenate([rng.choice(m, 60_000), rng.choice(w, min(len(w), 20_000), replace=False)]))
        xs.append(cells(q, pick)), ys.append(q["water"].ravel()[pick])
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=200, random_state=0).fit(np.concatenate(xs), np.concatenate(ys))


CUTS = np.round([*np.arange(0.1, 0.96, 0.05), 0.97, 0.98, 0.99, 0.995], 3)


def score_at(chance, d, pick):
    water, sure = d["water"].ravel()[pick], ~d["unsure"].ravel()[pick]
    return [[int(((chance > c) & water & sure).sum()), int(((chance > c) & ~water & sure).sum()), int(((chance <= c) & water & sure).sum())] for c in CUTS]


def pick_cut(scores, places):
    floods = sorted({p["flood"] for p in places})
    by = lambda i: np.mean([grade(np.sum([s[i] for s, p in zip(scores, places) if p["flood"] == f], 0))["overlap"] for f in floods])  # noqa: E731
    return round(float(CUTS[max(range(len(CUTS)), key=by)]), 3)


if __name__ == "__main__":
    main()
