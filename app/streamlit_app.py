"""Demo: score a face photo, see what drove the score, and test how stable it is.

    streamlit run app/streamlit_app.py
"""

import base64
import hashlib
import html
import io
import sys
import threading
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

# Lets the app run from a plain copy of the repository, without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import findings

from deepfake_audit.config import ROOT
from deepfake_audit.explain import overlay
from deepfake_audit.models import DISPLAY_NAMES
from deepfake_audit.predictor import CHECKPOINT_DIR, Predictor, open_image
from deepfake_audit.weights import fetch_checkpoints

SAMPLES = sorted((Path(__file__).parent / "samples").glob("*.jpg"))

st.set_page_config(page_title="Face deepfake detector", page_icon=":material/frame_inspect:", layout="wide")
st.html(f"<style>{(Path(__file__).parent / 'style.css').read_text()}</style>")


@st.cache_resource(show_spinner="Downloading the models. This happens once and can take a minute…", ttl=600)
def download_models():
    return fetch_checkpoints(CHECKPOINT_DIR)


@st.cache_resource
def model_lock():
    """Visitors share the models, so photos are analysed one at a time."""
    return threading.Lock()


@st.cache_resource(show_spinner="Loading models…")
def load_predictor(_files):
    return Predictor.from_directory()


@st.cache_data(show_spinner="Reading the photo…", max_entries=8, ttl=600)
def analyse(_predictor, _image, key):
    with model_lock():
        labels, views, scores = _predictor.stress_test(_image)
        heatmaps = {name: _predictor.heatmap(name, _image) for name in _predictor.models}
    return labels, views, scores, heatmaps


def verdict(scores):
    fake = [name for name, values in scores.items() if values[0] >= 0.5]
    if len(scores) == 1:
        return f"{DISPLAY_NAMES[next(iter(scores))]} reads this as {'fake' if fake else 'real'}"
    if not fake:
        return "Both models read this as real"
    if len(fake) == len(scores):
        return "Both models read this as fake"
    return "The models disagree on this one"


def reading(name, score):
    return f"""<div class="reading"><div class="reading-top"><span>{DISPLAY_NAMES[name]}</span>
      <strong>{score:.0%} fake</strong></div>
      <div class="scale" role="img" aria-label="{score:.0%} on a scale from real to fake"><i style="left:{score * 100:.1f}%"></i></div>
      <div class="ends"><span>Real</span><span>Fake</span></div></div>"""


def data_uri(image):
    thumbnail = image.copy()
    thumbnail.thumbnail((360, 360))
    buffer = io.BytesIO()
    thumbnail.save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def contact_sheet(labels, views, scores):
    frames = []
    for i, (label, view) in enumerate(zip(labels, views)):
        crossed = {name: (values[i] >= 0.5) != (values[0] >= 0.5) for name, values in scores.items()}
        rows = "".join(
            f'<span class="{"crossed" if crossed[name] else ""}"><span>{DISPLAY_NAMES[name].split("-")[0]}</span>{values[i]:.0%}</span>'
            for name, values in scores.items())
        frames.append(f'<figure class="frame {"flipped" if any(crossed.values()) else ""}"><div class="photo">'
                      f'<img src="{data_uri(view)}" alt="{html.escape(label)}"></div>'
                      f"<figcaption><b>{html.escape(label)}</b>{rows}</figcaption></figure>")
    return f'<div class="sheet">{"".join(frames)}</div>', sum("flipped" in frame for frame in frames)


def choose_photo():
    """Return the bytes of an upload or a sample, or None."""
    upload = st.file_uploader("Choose a photo cropped to one face", type=["jpg", "jpeg", "png", "webp"])
    if upload is not None:
        return upload.getvalue()
    names = {f"Portrait {i}": path for i, path in enumerate(SAMPLES, 1)}
    picked = st.segmented_control("Or try an AI-generated portrait", list(names)) if names else None
    if picked:
        return names[picked].read_bytes()
    st.caption("Photos are analysed on the computer running this app and are not saved to disk.")
    return None


def check_tab():
    errors = download_models()
    files = tuple((p.name, p.stat().st_mtime) for p in sorted(CHECKPOINT_DIR.glob("*_best.pt")))
    if not files:
        st.subheader("The models are not available yet")
        st.markdown(
            "They could not be downloaded. Reload the page in a few minutes. If you run this app yourself, you can also "
            "put `efficientnet_best.pt`, `swin_best.pt` or both in the `checkpoints` folder.\n\n"
            "**How far to trust it** works without a model.")
        return
    try:
        predictor = load_predictor(files)
    except Exception as error:  # a damaged or mismatched file should not take the page down
        st.error(f"A model file could not be loaded. Check that it matches the EfficientNet-B0 or Swin-Tiny setup. ({error})")
        return

    if errors:
        st.warning("One model could not be downloaded, so only the other is shown.")
    content = choose_photo()
    if content is None:
        return
    try:
        image = open_image(io.BytesIO(content))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        st.error("This file could not be read as an image. Try a JPG or PNG.")
        return
    image.thumbnail((1600, 1600))
    key = (files, hashlib.sha256(content).hexdigest())
    labels, views, scores, heatmaps = analyse(predictor, image, key)

    left, right = st.columns([5, 6], gap="large")
    with left:
        options = ["Photo"] + [DISPLAY_NAMES[name] for name in scores]
        view = st.segmented_control("Show what influenced the score", options, default="Photo") or "Photo"
        name = next((n for n in scores if DISPLAY_NAMES[n] == view), None)
        st.image(overlay(image, heatmaps[name]) if name else image, width="stretch")
        if name:
            st.caption("Stronger colour means the area pushed the score towards fake. It does not mark where an edit was made.")
    with right:
        st.html(f'<p class="verdict">{verdict(scores)}</p>' + "".join(reading(n, v[0]) for n, v in scores.items()))
        st.markdown("Treat this as a hint, not proof. On DF40, a set of deepfakes from other methods, these models "
                    "missed about 7 in 10 fakes, so **a low score does not mean a photo is real**.")

    st.header("Does the answer hold up?")
    sheet, flips = contact_sheet(labels, views, scores)
    if flips:
        st.markdown(f"The answer changed in {flips} of {len(labels) - 1} altered copies, circled below. Be wary of this result.")
    else:
        st.markdown("The answer stayed the same in every altered copy. That shows it is stable, not that it is correct.")
    st.html(sheet)


def findings_tab():
    clean, noise = findings.load(ROOT / "results")
    st.header("Good scores did not carry over to new fakes")
    st.markdown("Both models ranked real and fake photos almost perfectly on images like their training data. On DF40, a set "
                "of deepfakes made with other methods, they caught only about 3 in 10 fakes.")
    st.altair_chart(findings.transfer_chart(clean), width="stretch")

    st.header("Adding noise raised scores on DF40")
    st.markdown("Strong noise made both models worse on familiar images but gave better DF40 scores. This project did not "
                "establish why, but it is a reason to be careful with any single score.")
    for column, split in zip(st.columns(2), ("Familiar images", "DF40")):
        column.altair_chart(findings.noise_chart(noise, split), width="stretch")

    st.caption("AUROC measures how well a model ranks fakes above real photos: 1 is perfect and 0.5 is chance. "
               "Each model was trained once. Noise results average three noise patterns.")
    with st.expander("See the numbers"):
        st.dataframe(clean.round(4), hide_index=True)
        st.dataframe(noise.round(4), hide_index=True)


st.title("Is this face real?")
st.markdown("Two image classifiers score a face photo. You can see what influenced them and whether the answer survives small changes to the image.")
check, trust = st.tabs(["Check a photo", "How far to trust it"])
with check:
    check_tab()
with trust:
    findings_tab()
