"""Click matching landmarks on H&E (left) and 204°-placed DAPI (right) for registration TRE.

    conda run -n virtual-tissue python scripts/Causer_et_al_2023/method_selection/pick_landmarks.py --work outputs/valis_mar21

Click a structure on each side (vessels, gland corners, tears; not single nuclei). Aim for 15–25
pairs across the piece. Keys: u undo, h haematoxylin view, +/- zoom, 0 reset, q save and quit.
Writes <work>/landmarks.csv (x_he, y_he, x_dapi, y_dapi, he.png px); existing pairs are kept.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from PIL import Image
from skimage.color import rgb2hed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--moving", default="dapi_init204.tif")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or args.work / "landmarks.csv"

    he = np.asarray(Image.open(args.work / "he.png"))[..., :3]
    hem = rgb2hed(he)[..., 0]
    hem = np.clip(hem / np.percentile(hem, 99.5), 0, 1)
    dapi = tifffile.imread(args.work / args.moving).astype(float)
    dapi = np.clip(dapi / np.percentile(dapi[dapi > 0], 99.5), 0, 1)

    pairs = pd.read_csv(out).values.tolist() if out.exists() else []
    pending = {"he": None, "dapi": None}
    state = {"show_hem": False}

    plt.rcParams["keymap.home"] = ["home"]  # free 'h'
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(18, 8), sharex=True, sharey=True)
    imL = axL.imshow(he)
    axR.imshow(dapi, cmap="gray")
    for a, t in [(axL, "H&E"), (axR, "CODEX DAPI (204° placement)")]:
        a.set_title(t)
        a.set_axis_off()
    artists = []

    def redraw():
        for a in artists:
            a.remove()
        artists.clear()
        for i, (xh, yh, xd, yd) in enumerate(pairs):
            for ax, x, y in [(axL, xh, yh), (axR, xd, yd)]:
                artists.append(ax.plot(x, y, "+", c="cyan", ms=14, mew=2)[0])
                artists.append(ax.text(x + 4, y - 4, str(i + 1), c="cyan", fontsize=10))
        for key, ax in [("he", axL), ("dapi", axR)]:
            if pending[key] is not None:
                artists.append(ax.plot(*pending[key], "x", c="orange", ms=14, mew=2)[0])
        fig.suptitle(f"{len(pairs)} pairs  |  u undo, h haematoxylin, +/- zoom, 0 reset, q save")
        fig.canvas.draw_idle()

    def on_click(ev):
        if ev.inaxes not in (axL, axR) or ev.button != 1 or fig.canvas.toolbar.mode:
            return
        pending["he" if ev.inaxes is axL else "dapi"] = (ev.xdata, ev.ydata)
        if pending["he"] and pending["dapi"]:
            pairs.append([*pending["he"], *pending["dapi"]])
            pending.update(he=None, dapi=None)
        redraw()

    full = (axL.get_xlim(), axL.get_ylim())

    def on_key(ev):
        if ev.key == "u" and pairs:
            pairs.pop()
        elif ev.key == "h":
            state["show_hem"] = not state["show_hem"]
            imL.set_data(np.dstack([1 - hem] * 3) if state["show_hem"] else he)
        elif ev.key in ("+", "=", "-") and ev.inaxes in (axL, axR):
            f = 0.5 if ev.key in ("+", "=") else 2.0
            (x0, x1), (y0, y1) = axL.get_xlim(), axL.get_ylim()
            axL.set_xlim(ev.xdata + (np.array([x0, x1]) - ev.xdata) * f)
            axL.set_ylim(ev.ydata + (np.array([y0, y1]) - ev.ydata) * f)
        elif ev.key == "0":
            axL.set_xlim(full[0])
            axL.set_ylim(full[1])
        redraw()

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    redraw()
    plt.tight_layout()
    plt.show()

    pd.DataFrame(pairs, columns=["x_he", "y_he", "x_dapi", "y_dapi"]).to_csv(out, index=False)
    print(f"saved {len(pairs)} pairs to {out}")


if __name__ == "__main__":
    main()
