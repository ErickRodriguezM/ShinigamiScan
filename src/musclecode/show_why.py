"""The "show why" picture: one figure with the scan slice shown four ways and the ranked candidate diseases listed under it. No clicking needed.

Panels: (1) muscles coloured by fat severity band; (2-4) the same slice coloured for candidate disease 1, 2 and 3: green = muscle supports the candidate,
red = contradicts it, blue = not compared (no atlas cell or not gradable), dark grey = unable to assess. Muscle names are printed on the image.
Masks come from segmentation.masks_from_labelmap, the same function that produced the grades, so colours and table cannot disagree.
Nothing is written. Keys: left/right = station, up/down = slice, `a` = jump to the most informative slice, click = details of a muscle.
Coordinates: (z, y, x) voxel indices, 0-based.
"""
from __future__ import annotations

import numpy as np

from .config import atlas_cells
from .segmentation import masks_from_labelmap

BAND_COL = {"none": (0.15, 0.55, 0.9), "mild": (0.45, 0.8, 0.9), "moderate": (1.0, 0.75, 0.1), "severe": (0.95, 0.3, 0.1), "end-stage": (0.6, 0.0, 0.0)}
UNABLE, NOT_COMPARED, SUPPORT, CONTRA = (0.35, 0.35, 0.35), (0.3, 0.45, 0.95), (0.1, 0.75, 0.2), (0.9, 0.1, 0.1)


def short(m: str) -> str:
    return m.replace("gastrocnemius", "gastroc").replace("biceps_femoris", "BF").replace("vastus", "vast").replace("_", " ")[:14]


class WhyView:
    def __init__(self, res: dict, store: dict, cfg: dict):
        self.res, self.store, self.cfg = res, store, cfg
        self.dis = res["disease"]
        self.keys = sorted(k for k in store if k[0] == self.dis)
        self.rows = {(r["muscle"], r["side"]): r for r in res["rows"]}
        self.cands = [r for r in res["ranked"] if r.get("disease")][:3]
        self.bands = cfg["thresholds"]["report"]["severity_bands"]
        self.st = 0
        self.st, self.k = self.best_station_and_slice()

    def _d(self):
        return self.store[self.keys[self.st]]

    def slice_masks(self, k: int | None = None) -> dict:
        """{(muscle, side): 2D bool mask} on one slice, from the same mapping that produced the grades."""
        d, k = self._d(), (self.k if k is None else k)
        m = masks_from_labelmap(d["labelmap"][k:k + 1], d["names"], self.cfg)
        return {ms: a[0] for ms, a in m.items() if ms[0] != "__unmapped__" and a.any()}

    def best_slice(self) -> int:
        """Slice with the most pixels belonging to graded muscles."""
        d = self._d(); n = d["labelmap"].shape[0]
        best, best_n = n // 2, -1
        for k in range(0, n, max(1, n // 12)):
            c = self._score(k)
            if c > best_n:
                best, best_n = k, c
        return best

    def _score(self, k: int) -> int:
        return sum(int(a.sum()) for ms, a in self.slice_masks(k).items() if (self.rows.get(ms) or {}).get("grade") is not None)

    def best_station_and_slice(self) -> tuple[int, int]:
        """Open on the station and slice with the most pixels of graded muscle (an empty first station must not be what you see first)."""
        best, best_n = (0, self._d()["labelmap"].shape[0] // 2), -1
        for st in range(len(self.keys)):
            self.st = st
            n = self._d()["labelmap"].shape[0]
            for k in range(0, n, max(1, n // 12)):
                c = self._score(k)
                if c > best_n:
                    best, best_n = (st, k), c
        self.st = best[0]
        return best

    def move_station(self, step: int):
        self.st = (self.st + step) % len(self.keys); self.k = self.best_slice()

    def move_slice(self, step: int):
        self.k = int(np.clip(self.k + step, 0, self._d()["labelmap"].shape[0] - 1))

    def band(self, ms) -> str | None:
        r = self.rows.get(ms)
        return None if r is None or r["grade"] is None else self.bands.get(r["grade"], r["grade"])

    def colour(self, ms, mode) -> tuple:
        b = self.band(ms)
        if b is None:
            return UNABLE
        if mode == "grade":
            return BAND_COL.get(b, UNABLE)
        c = self.cands[mode]
        return SUPPORT if ms[0] in c["supports"] else (CONTRA if ms[0] in c["contradicts"] else NOT_COMPARED)

    def overlay(self, mode, masks=None) -> np.ndarray:
        masks = masks if masks is not None else self.slice_masks()
        h, w = self._d()["labelmap"].shape[1:]
        out = np.zeros((h, w, 4), np.float32)
        for ms, a in masks.items():
            out[a, :3] = self.colour(ms, mode); out[a, 3] = 0.6
        return out

    def describe(self, y: int, x: int) -> str:
        for ms, a in self.slice_masks().items():
            if 0 <= y < a.shape[0] and 0 <= x < a.shape[1] and a[y, x]:
                r = self.rows.get(ms)
                txt = [f"{ms[0].replace('_', ' ')} ({ms[1]})"]
                if r is None or r["grade"] is None:
                    txt.append(f"unable to assess: {r['qc'] if r else 'no row'}")
                else:
                    txt.append(f"grade {r['grade']} ({self.bands.get(r['grade'], r['grade'])}), fat {r['fat_fraction']:.0%}, volume {r['volume_ml']} mL")
                for c in self.cands:
                    cell = atlas_cells(self.cfg["atlas"][c["disease"]], groups=self.cfg.get("groups")).get(ms[0])
                    v = "supports" if ms[0] in c["supports"] else ("contradicts" if ms[0] in c["contradicts"] else "not compared")
                    txt.append(f"  {c['disease']}: {v}" + (f" (atlas {'affected' if cell['value'] == 1 else 'spared'}, {(cell.get('source') or '')[:60]})" if cell else ""))
                return "\n".join(txt)
        return "no muscle at this spot (background, bone or an unmapped label)"

    def table_text(self) -> str:
        if not self.cands:
            return "Top candidates: no close match (too few muscles shared with any atlas pattern)."
        L = ["Top candidates (ranked pattern match, not a diagnosis):"]
        for i, c in enumerate(self.cands, 1):
            L.append(f" {i}. {c['disease']:6s} agreement {len(c['supports'])}/{c['n']} muscles, p={c['p']:.3f}, q={c['q']:.3f} "
                     f"({'significant' if c['significant'] else 'weak evidence'})")
            L.append(f"      supports: {', '.join(short(m) for m in c['supports']) or '-'}   |   contradicts: {', '.join(short(m) for m in c['contradicts']) or '-'}")
        return "\n".join(L)

    def status(self) -> str:
        ms = self.slice_masks()
        return f"muscles on this slice: {len(ms)}, graded: {sum(self.band(m) is not None for m in ms)}"


def render(v: "WhyView", fig=None):
    """Draw the panels (2 x 2) and the candidate table into `fig` (created if None). Returns the figure."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    fig = fig or plt.figure(figsize=(14, 11))
    fig.clear()
    d = v._d(); vol = d["volume"]; lo, hi = np.percentile(vol[vol > 0], [1, 99.5])
    masks = v.slice_masks()
    if masks:                                                  # zoom to the labelled region
        ys, xs = np.where(np.any(list(masks.values()), axis=0))
        y0, y1, x0, x1 = max(ys.min() - 15, 0), ys.max() + 15, max(xs.min() - 15, 0), xs.max() + 15
    else:
        y0, y1, x0, x1 = 0, vol.shape[1], 0, vol.shape[2]
    modes = ["grade"] + list(range(len(v.cands)))
    titles = ["Fat severity band"] + [f"Candidate {i + 1}: {c['disease']}   (green supports, red contradicts)" for i, c in enumerate(v.cands)]
    pos = [(0.01, 0.50), (0.51, 0.50), (0.01, 0.17), (0.51, 0.17)]
    for (mode, title), (px, py) in zip(zip(modes, titles), pos):
        ax = fig.add_axes([px, py + 0.03, 0.48, 0.30])
        ax.imshow(vol[v.k], cmap="gray", vmin=lo, vmax=hi); ax.imshow(v.overlay(mode, masks)); ax.axis("off")
        ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
        ax.set_title(title, fontsize=10)
        for ms, a in masks.items():
            if a.sum() > 60:
                ys, xs = np.where(a)
                ax.text(xs.mean(), ys.mean(), f"{short(ms[0])} {ms[1]}", fontsize=6, color="white", ha="center", va="center")
    if not masks or not any(v.band(m) is not None for m in masks):
        fig.text(0.5, 0.55, "No graded muscle on this slice.\nPress left/right for another station, up/down for another slice, or 'a'.", fontsize=14, ha="center", color="darkred")
    fig.text(0.01, 0.975, f"view {v.st + 1}/{len(v.keys)} ({v._d().get('model', 'wholebody')} model)   slice {v.k}   {v.status()}      keys: left/right station, up/down slice, a = best slice; click a muscle for details",
             fontsize=8)
    fig.legend(handles=[Patch(color=c, label=b) for b, c in BAND_COL.items()] + [Patch(color=UNABLE, label="unable to assess"),
               Patch(color=SUPPORT, label="supports"), Patch(color=CONTRA, label="contradicts"), Patch(color=NOT_COMPARED, label="not compared")],
               loc="upper center", ncol=9, fontsize=8, bbox_to_anchor=(0.5, 0.965), frameon=False)
    fig.text(0.01, 0.145, v.table_text(), fontsize=9, family="monospace", va="top")
    return fig


def launch(res: dict, store: dict, cfg: dict):
    import matplotlib.pyplot as plt
    v = WhyView(res, store, cfg)
    fig = render(v)
    
    def redraw():
        render(v, fig)
        fig.canvas.draw_idle()

    def on_key(e):
        if e.key in ("left", "right"): v.move_station(-1 if e.key == "left" else 1)
        elif e.key in ("up", "down"): v.move_slice(1 if e.key == "up" else -1)
        elif e.key == "a": v.k = v.best_slice()
        else: return
        redraw()

    def on_click(e):
        if e.inaxes is not None and e.xdata is not None:
            txt = v.describe(int(round(e.ydata)), int(round(e.xdata)))
            for t in list(fig.texts):
                if getattr(t, "_why_info", False): t.remove()
            t = fig.text(0.50, 0.145, txt, fontsize=8, family="monospace", va="top"); t._why_info = True
            fig.canvas.draw_idle()

    fig.canvas.mpl_connect("key_press_event", on_key); fig.canvas.mpl_connect("button_press_event", on_click)
    plt.show()
