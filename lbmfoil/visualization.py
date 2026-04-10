# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np


def export_flow_animation_mp4(
    frames: list[np.ndarray],
    obstacle_mask: np.ndarray,
    out_path: Path,
    fps: int = 20,
) -> bool:
    if not frames:
        return False

    out_path.parent.mkdir(parents=True, exist_ok=True)

    first = np.ma.array(frames[0], mask=obstacle_mask)
    vmin = float(np.nanmin(first))
    vmax = float(np.nanmax(first))
    if vmax <= vmin:
        vmax = vmin + 1e-12

    fig, ax = plt.subplots(figsize=(9, 3.5), dpi=150)
    im = ax.imshow(first.T, origin="lower", cmap="viridis", vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title("Velocity Magnitude")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("|u|")

    def _update(i: int):
        frame = np.ma.array(frames[i], mask=obstacle_mask)
        im.set_array(frame.T)
        ax.set_title(f"Velocity Magnitude (frame {i + 1}/{len(frames)})")
        return (im,)

    anim = FuncAnimation(fig, _update, frames=len(frames), interval=max(1, int(1000 / max(1, fps))), blit=False)

    try:
        anim.save(str(out_path), writer="ffmpeg", fps=fps, bitrate=1800)
        return True
    except Exception:
        return False
    finally:
        plt.close(fig)
