"""VisionOps web demo (Gradio). Runs locally and on Hugging Face Spaces.

    python app.py            # http://127.0.0.1:7860
"""
from __future__ import annotations

import tempfile
from functools import lru_cache

import cv2
import gradio as gr
import numpy as np
from camhealth.degradations import apply_degradation

from visionops import config
from visionops.overlay import draw
from visionops.pipeline import VisionOps

SAMPLES = sorted((str(p) for p in (config.ROOT / "app" / "samples").glob("*.jpg")),
                 key=lambda s: "000000000257" not in s)  # busy street scene first
WEATHER = ["none", "fog", "glare", "rain", "soiling", "low_light", "blur"]
STATUS_EMOJI = {"OK": "🟢", "WARNING": "🟠", "FAILURE LIKELY": "🔴"}
MAX_VIDEO_FRAMES = 300


@lru_cache(maxsize=1)
def system() -> VisionOps:
    return VisionOps()


def _rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _summary(res_clean, res_bad, weather, severity) -> str:
    n0 = int(res_clean.detections.kept.sum())
    n1 = int(res_bad.detections.kept.sum())
    r = res_bad
    lines = [
        f"## {STATUS_EMOJI[r.status]} Detector status: {r.status}",
        f"**Detector failure risk:** {r.risk:.0%}  ·  **Camera health:** {r.health.health:.0f}/100 "
        f"(looks like *{r.health.cause.replace('_', ' ')}*)  ·  **Scene drift:** {r.drift:.2f}× normal",
        "",
        f"Objects found: **{n0}** on the original image → **{n1}** with "
        + (f"{weather.replace('_', ' ')} at severity {severity:.1f}" if weather != "none" else "no weather added"),
    ]
    if n0 and n1 < n0:
        lines.append(f"The detector lost **{(n0 - n1) / n0:.0%}** of its objects.")
    return "\n".join(lines)


def analyse(image, weather, severity):
    if image is None:
        return None, None, "Upload an image or pick a sample.", {}
    bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    if max(h, w) > 1280:
        s = 1280 / max(h, w)
        bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    vo = system()
    vo.reset()
    clean = vo.process(bgr)
    bad_img = bgr if weather == "none" else apply_degradation(bgr, weather, float(severity), seed=7)
    vo.reset()
    bad = vo.process(bad_img)
    signals = {k: round(v, 3) for k, v in bad.signals.items()}
    return _rgb(draw(bgr, clean)), _rgb(draw(bad_img, bad)), _summary(clean, bad, weather, severity), signals


def analyse_video(video_path, weather, severity, ramp):
    if not video_path:
        return None, None, "Upload a short video."
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or MAX_VIDEO_FRAMES
    n = min(total, MAX_VIDEO_FRAMES)
    vo = system()
    vo.reset()
    out_path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    writer, risks, statuses = None, [], []
    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        if w > 960:
            frame = cv2.resize(frame, (960, int(h * 960 / w)), interpolation=cv2.INTER_AREA)
        if weather != "none":
            sev = float(severity) * (i / max(n - 1, 1) if ramp else 1.0)
            frame = apply_degradation(frame, weather, sev, seed=3, t=i)
        res = vo.process(frame, video=True)
        risks.append(res.risk_smooth)
        statuses.append(res.status)
        vis = draw(frame, res)
        if writer is None:
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (vis.shape[1], vis.shape[0]))
        writer.write(vis)
    cap.release()
    if writer is None:
        return None, None, "Could not read that video."
    writer.release()
    import pandas as pd

    df = pd.DataFrame({"frame": range(len(risks)), "failure risk": risks})
    first = next((i for i, s in enumerate(statuses) if s != "OK"), None)
    msg = (f"Processed {len(risks)} frames. "
           + (f"First warning at frame {first} ({first / fps:.1f} s)." if first is not None else "No warnings raised."))
    return out_path, df, msg


def load_results():
    p = config.REPORTS / "results.md"
    al = config.REPORTS / "active_learning" / "results.md"
    text = p.read_text() if p.exists() else "Run `python scripts/evaluate.py` to generate results."
    if al.exists():
        text += "\n\n" + al.read_text()
    return text


with gr.Blocks(title="VisionOps") as demo:
    gr.Markdown(
        "# VisionOps\n"
        "**A perception system that knows when it's failing.** An object detector (YOLO11n) is watched by a "
        "failure monitor that combines camera health, detector confidence and scene drift into one "
        "**failure risk**. Add weather to an image and watch the detector lose objects, and the monitor notice."
    )
    with gr.Tab("Image"):
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.Image(label="Image", type="numpy", value=SAMPLES[0] if SAMPLES else None)
                weather = gr.Dropdown(WEATHER, value="fog", label="Add weather / camera problem")
                severity = gr.Slider(0.0, 1.0, value=0.7, step=0.05, label="Severity")
                btn = gr.Button("Analyse", variant="primary")
                gr.Examples(SAMPLES, inputs=inp)
            with gr.Column(scale=2):
                with gr.Row():
                    out_clean = gr.Image(label="Original")
                    out_bad = gr.Image(label="With problem")
                summary = gr.Markdown()
                sig = gr.JSON(label="Signals the risk model uses")
        io = ([inp, weather, severity], [out_clean, out_bad, summary, sig])
        btn.click(analyse, *io)
        weather.change(analyse, *io)
        severity.release(analyse, *io)
        demo.load(analyse, *io)

    with gr.Tab("Video"):
        gr.Markdown(f"Upload a short clip (first {MAX_VIDEO_FRAMES} frames are used). "
                    "Optionally add weather that builds up over the clip.")
        with gr.Row():
            with gr.Column():
                vin = gr.Video(label="Video")
                vweather = gr.Dropdown(WEATHER, value="fog", label="Add weather")
                vsev = gr.Slider(0.0, 1.0, value=0.8, step=0.05, label="Max severity")
                ramp = gr.Checkbox(value=True, label="Build up gradually")
                vbtn = gr.Button("Process video", variant="primary")
            with gr.Column():
                vout = gr.Video(label="Annotated")
                plot = gr.LinePlot(x="frame", y="failure risk", y_lim=[0, 1], label="Failure risk over time")
                vmsg = gr.Markdown()
        vbtn.click(analyse_video, [vin, vweather, vsev, ramp], [vout, plot, vmsg])

    with gr.Tab("Results"):
        gr.Markdown(load_results())
        imgs = [str(config.REPORTS / n) for n in ("roc_failure.png", "recall_and_risk_vs_severity.png",
                                                   "map_by_condition.png") if (config.REPORTS / n).exists()]
        if imgs:
            gr.Gallery(imgs, columns=3, height="auto", label="Evaluation plots")

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="teal"))
