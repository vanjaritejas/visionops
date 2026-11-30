"""Render the README figures from the real pipeline.

docs/images/before_after.jpg : clean vs heavy fog, with detections and status
docs/images/fog_rampup.gif   : fog building up frame by frame, risk rising, status changing
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from camhealth.degradations import apply_degradation  # noqa: E402

from visionops import config  # noqa: E402
from visionops.overlay import draw  # noqa: E402
from visionops.pipeline import VisionOps  # noqa: E402

OUT = config.ROOT / "docs" / "images"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(config.ROOT / "app" / "samples" / "coco_000000000257.jpg"))
    vo = VisionOps()

    clean = draw(img, vo.process(img))
    vo.reset()
    fog = apply_degradation(img, "fog", 0.7, seed=7)
    foggy = draw(fog, vo.process(fog))
    gap = np.full((img.shape[0], 12, 3), 255, np.uint8)
    cv2.imwrite(str(OUT / "before_after.jpg"), np.hstack([clean, gap, foggy]), [cv2.IMWRITE_JPEG_QUALITY, 88])

    vo.reset()
    frames = []
    n = 36
    for t in range(n):
        sev = 0.9 * max(0.0, (t - 4) / (n - 10))
        f = apply_degradation(img, "fog", min(sev, 0.9), seed=7, t=t) if sev > 0 else img
        vis = draw(f, vo.process(f, video=True))
        vis = cv2.resize(vis, (vis.shape[1] * 3 // 4, vis.shape[0] * 3 // 4), interpolation=cv2.INTER_AREA)
        frames.append(Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)))
    frames += [frames[-1]] * 8
    frames[0].save(OUT / "fog_rampup.gif", save_all=True, append_images=frames[1:], duration=120, loop=0,
                   optimize=True)
    print("wrote", OUT / "before_after.jpg", OUT / "fog_rampup.gif")


if __name__ == "__main__":
    main()
