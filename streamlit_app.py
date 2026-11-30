"""VisionOps web app (Streamlit). Runs locally and on Streamlit Community Cloud.

    streamlit run streamlit_app.py
"""
from __future__ import annotations

import io
import json
import os
import tempfile

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from camhealth.degradations import apply_degradation
from PIL import Image

from visionops import config
from visionops.overlay import draw
from visionops.pipeline import VisionOps

st.set_page_config(page_title="VisionOps", page_icon="📷", layout="wide")

SAMPLES = sorted((config.ROOT / "app" / "samples").glob("*.jpg"), key=lambda p: "000000000257" not in p.name)
WEATHER = ["fog", "rain", "blur", "soiling", "low_light", "glare", "none"]
STATUS_ICON = {"OK": "🟢", "WARNING": "🟠", "FAILURE LIKELY": "🔴"}
MAX_VIDEO_SECONDS = 10    # longer clips are cut
VIDEO_SAMPLES = 50        # frames analysed, spread evenly over the clip
VIDEO_WIDTH = 640         # the size the risk model was trained on


def usable_cpus() -> int:
    """CPUs this container may really use. Cloud containers often report the host's
    core count; PyTorch then starts dozens of threads that fight over 1-2 CPUs."""
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if quota != "max":
            return max(1, int(int(quota) / int(period)))
    except (OSError, ValueError):
        pass
    return max(1, min(os.cpu_count() or 1, 8))


@st.cache_resource(show_spinner="Loading YOLO11n and the failure monitor…")
def system() -> VisionOps:
    import torch

    n = usable_cpus()
    torch.set_num_threads(n)
    cv2.setNumThreads(n)
    return VisionOps()


def rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def fit(bgr, max_side=1280):
    h, w = bgr.shape[:2]
    if max(h, w) <= max_side:
        return bgr
    s = max_side / max(h, w)
    return cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


@st.cache_data(max_entries=64, show_spinner="Running the detector and the failure monitor…")
def analyse_image(img: np.ndarray, weather: str, severity: float) -> dict:
    """Clean vs degraded analysis. Cached: the same image and settings never run twice,
    which keeps CPU use low on the shared free server."""
    vo = system()
    vo.reset()
    clean = vo.process(img)
    bad_img = img if weather == "none" else apply_degradation(img, weather, severity, seed=7)
    vo.reset()
    bad = vo.process(bad_img)
    return {
        "clean_vis": rgb(draw(img, clean)), "bad_vis": rgb(draw(bad_img, bad)),
        "n0": int(clean.detections.kept.sum()), "n1": int(bad.detections.kept.sum()),
        "status": bad.status, "risk": bad.risk, "risk0": clean.risk, "health": bad.health.health,
        "cause": bad.health.cause, "drift": bad.drift,
        "signals": {k: round(v, 3) for k, v in bad.signals.items()},
    }


def analyse_video(vo, path, weather, severity, ramp, on_progress=lambda k, m: None):
    """Analyse VIDEO_SAMPLES frames spread over the first MAX_VIDEO_SECONDS of a clip."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or int(fps * MAX_VIDEO_SECONDS)
    n = min(total, int(fps * MAX_VIDEO_SECONDS))
    picks = set(np.linspace(0, n - 1, min(VIDEO_SAMPLES, n)).round().astype(int).tolist()) if n else set()
    vo.reset()
    rows, gif = [], []
    for i in range(n):
        if i not in picks:
            if not cap.grab():  # skip without decoding: cheap
                break
            continue
        ok, frame = cap.read()
        if not ok:
            break
        frame = fit(frame, VIDEO_WIDTH)
        if weather != "none":
            sev = float(severity) * (i / max(n - 1, 1) if ramp else 1.0)
            frame = apply_degradation(frame, weather, sev, seed=3, t=i)
        res = vo.process(frame, video=True)
        rows.append({"time (s)": i / fps, "failure risk": res.risk_smooth, "status": res.status,
                     "objects": int(res.detections.kept.sum())})
        small = cv2.resize(draw(frame, res), (480, int(frame.shape[0] * 480 / frame.shape[1])))
        gif.append(Image.fromarray(rgb(small)))
        on_progress(len(rows), len(picks))
    cap.release()
    return rows, gif


st.title("📷 VisionOps")
st.markdown(
    "**An object detector that knows when it's failing.** YOLO11n is watched by a failure monitor that "
    "combines camera health, detector confidence and scene drift into one **failure risk**. "
    "Add weather to an image and watch the detector lose objects, and the monitor notice. "
    "[Code on GitHub](https://github.com/vanjaritejas/visionops)"
)

tab_img, tab_vid, tab_res = st.tabs(["Image", "Video", "Results"])

# ------------------------------------------------------------------ image
with tab_img:
    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        up = st.file_uploader("Upload an image (or use a sample below)", type=["jpg", "jpeg", "png", "webp"])
        sample = st.selectbox("Sample", SAMPLES, format_func=lambda p: p.stem.replace("coco_", "COCO "),
                              disabled=up is not None)
    with c2:
        weather = st.selectbox("Add weather / camera problem", WEATHER, index=0)
    with c3:
        severity = st.slider("Severity", 0.0, 1.0, 0.7, 0.05, disabled=weather == "none")

    if up is not None:
        img = cv2.cvtColor(np.array(Image.open(up).convert("RGB")), cv2.COLOR_RGB2BGR)
    else:
        img = cv2.imread(str(sample))
    img = fit(img)

    a = analyse_image(img, weather, float(severity))

    left, right = st.columns(2)
    left.image(a["clean_vis"], caption="Original", width="stretch")
    right.image(a["bad_vis"], caption=f"With {weather.replace('_', ' ')}"
                if weather != "none" else "No problem added", width="stretch")

    n0, n1 = a["n0"], a["n1"]
    st.subheader(f"{STATUS_ICON[a['status']]} Detector status: {a['status']}")
    m = st.columns(4)
    m[0].metric("Detector failure risk", f"{a['risk']:.0%}", f"{(a['risk'] - a['risk0']) * 100:+.0f} pts",
                delta_color="inverse")
    m[1].metric("Camera health", f"{a['health']:.0f}/100", a["cause"].replace("_", " "), delta_color="off")
    m[2].metric("Objects found", n1, n1 - n0)
    m[3].metric("Scene drift", f"{a['drift']:.2f}×", "1 = normal", delta_color="off")
    if n0 and n1 < n0:
        st.caption(f"The detector lost {(n0 - n1) / n0:.0%} of the objects it found on the original image.")
    with st.expander("Signals the risk model uses"):
        st.json(a["signals"])

# ------------------------------------------------------------------ video
with tab_vid:
    st.markdown(f"Upload a short clip (up to {MAX_VIDEO_SECONDS} s is used; {VIDEO_SAMPLES} frames spread across "
                "it are analysed, so it takes well under a minute on the free server). Optionally add a problem "
                "that builds up over the clip, and watch the risk rise.")
    vc1, vc2, vc3 = st.columns([2, 1, 1])
    vid = vc1.file_uploader("Video", type=["mp4", "mov", "avi", "mkv"])
    vweather = vc2.selectbox("Add problem", WEATHER, index=0, key="vw")
    vsev = vc3.slider("Max severity", 0.0, 1.0, 0.8, 0.05, key="vs")
    ramp = vc3.checkbox("Build up gradually", value=True)
    if vid is not None and st.button("Process video", type="primary"):
        with tempfile.NamedTemporaryFile(suffix=".mp4") as tmp:
            tmp.write(vid.read())
            tmp.flush()
            bar = st.progress(0.0, "Processing…")
            rows, gif = analyse_video(system(), tmp.name, vweather, vsev, ramp,
                                      lambda k, m: bar.progress(k / m, f"Frame {k}/{m}"))
        bar.empty()
        if not rows:
            st.error("Could not read that video.")
        else:
            df = pd.DataFrame(rows)
            buf = io.BytesIO()
            gif[0].save(buf, format="GIF", save_all=True, append_images=gif[1:], duration=150, loop=0)
            g1, g2 = st.columns(2)
            g1.image(buf.getvalue(), caption=f"Annotated ({len(gif)} analysed frames)", width="stretch")
            g2.line_chart(df, x="time (s)", y="failure risk")
            g2.line_chart(df, x="time (s)", y="objects")
            first = df.index[df.status != "OK"]
            st.info(f"Processed {len(df)} frames. "
                    + (f"First warning at {df.loc[first[0], 'time (s)']:.1f} s." if len(first) else
                       "No warnings raised."))

# ------------------------------------------------------------------ results
with tab_res:
    p = config.REPORTS / "metrics.json"
    if p.exists():
        r = json.load(open(p))
        st.markdown("Benchmark: COCO128 split by image (64 train / 64 test), each image re-rendered with "
                    "6 camera problems × 4 severities. **Failure** = the detector finds less than half of "
                    "the objects it finds on the clean image.")
        k = st.columns(3)
        d = r["deployed_thresholds"]
        k[0].metric("Failure prediction (test AUROC)", f"{d['test AUROC of deployed model']:.3f}")
        k[1].metric("Failures caught at warning level", f"{d['failures caught (risk >= warn)']:.0%}")
        k[2].metric("False alarms on clean frames", f"{d['false alarms on clean frames']:.1%}")
        st.subheader("Detector accuracy by condition")
        st.dataframe(pd.DataFrame(r["map_by_condition"]).T.round(3), width="stretch")
        st.subheader("Which signals predict failure?")
        st.dataframe(pd.DataFrame(r["failure_prediction"]).T[["auroc", "ap", "kind"]]
                     .rename(columns={"auroc": "test AUROC", "ap": "test avg precision", "kind": "model"}),
                     width="stretch")
    for name in ("recall_and_risk_vs_severity.png", "roc_failure.png"):
        if (config.REPORTS / name).exists():
            st.image(str(config.REPORTS / name), width="stretch")
    al = config.REPORTS / "active_learning" / "results.md"
    if al.exists():
        st.markdown(al.read_text().replace("# Active learning", "### Active learning"))
        st.caption("Negative result: COCO128 test images were in YOLO11n's own training data, so fine-tuning "
                   "can only move away from them. See the README for the full explanation.")
