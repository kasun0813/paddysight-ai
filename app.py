import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

HERE = Path(__file__).parent
LIMIT = 0.80  # below this confidence, the app says it is not sure

CAUSES = {
    "bacterial_leaf_blight": "Bacteria",
    "bacterial_leaf_streak": "Bacteria",
    "bacterial_panicle_blight": "Bacteria",
    "blast": "Fungus",
    "brown_spot": "Fungus",
    "dead_heart": "Stem borer insect",
    "downy_mildew": "Fungus-like organism",
    "hispa": "Hispa beetle",
    "tungro": "Virus, spread by leafhoppers",
}

st.set_page_config(page_title="PaddySight AI", page_icon="🌾", layout="wide")


@st.cache_resource(show_spinner="Loading the model...")
def load_model():
    model = tf.keras.models.load_model(HERE / "model.keras", compile=False)
    settings = json.loads((HERE / "settings.json").read_text())
    return model, settings


def nice(name):
    return name.replace("_", " ").capitalize()


def prepare(photo, variety, age, s):
    """Same steps as in training."""
    size = s["img_size"]
    photo = ImageOps.exif_transpose(photo).convert("RGB")
    small = np.array(photo.resize((size, size), Image.NEAREST))
    info = [float(variety == v) for v in s["varieties"]]
    info.append((age - s["age_mean"]) / s["age_std"])
    return small, np.array(info, dtype="float32")


def predict_with_heatmap(model, small, info):
    """Returns the 10 probabilities and a Grad-CAM heatmap."""
    base = model.get_layer("efficientnetb0")
    dense1, dense2, last = [l for l in model.layers if isinstance(l, tf.keras.layers.Dense)]
    maps = base(tf.constant(small[None], tf.float32), training=False)
    with tf.GradientTape() as tape:
        tape.watch(maps)
        x = tf.reduce_mean(maps, axis=(1, 2))
        y = dense2(dense1(tf.constant(info[None])))
        p = last(tf.concat([x, y], axis=1))
        score = tf.math.log(tf.reduce_max(p[0]))
    weights = tf.reduce_mean(tape.gradient(score, maps), axis=(1, 2), keepdims=True)
    heat = tf.nn.relu(tf.reduce_sum(weights * maps, axis=-1))[0]
    heat = heat / (tf.reduce_max(heat) + 1e-8)
    heat = tf.image.resize(heat[..., None], small.shape[:2])[..., 0].numpy()
    # blue -> red, drawn over the photo
    color = np.stack([heat, 1 - np.abs(2 * heat - 1), 1 - heat], axis=-1) * 255
    return p[0].numpy(), (0.6 * small + 0.4 * color).astype("uint8")


def check_page():
    st.title("🌾 PaddySight AI")
    st.write("Upload a paddy photo to check it for 9 common diseases and pests.")
    model, s = load_model()

    left, right = st.columns(2, gap="large")
    with left:
        upload = st.file_uploader("Paddy photo", type=["jpg", "jpeg", "png"])
        samples = sorted((HERE / "samples").glob("*.jpg"))
        choice = None
        if samples and upload is None:
            choice = st.selectbox("Or try a sample", [None, *samples],
                                  format_func=lambda p: "Choose a sample" if p is None else nice(p.stem))
        variety = st.selectbox("Paddy variety", s["varieties"])
        age = st.slider("Crop age (days)", 45, 82, 60)

    source = upload or choice
    if source is None:
        right.info("The result will appear here.")
        return
    try:
        photo = Image.open(source)
        small, info = prepare(photo, variety, age, s)
    except Exception:
        right.error("This file could not be read. Please try another photo.")
        return

    p, picture = predict_with_heatmap(model, small, info)
    best, sure = s["classes"][int(p.argmax())], float(p.max())

    with right:
        if sure < LIMIT:
            st.warning(f"**Not sure.** The closest match is {nice(best)} ({sure:.0%}). "
                       "Try a clearer photo, or ask an agriculture officer.")
        elif best == "normal":
            st.success(f"**No disease signs found** ({sure:.0%} confident). Keep watching the crop.")
        else:
            st.error(f"**{nice(best)}** ({sure:.0%} confident)")
            st.write(f"**Cause:** {CAUSES[best]}")
            st.write("Confirm with an agriculture officer before any treatment.")

        st.subheader("Top 3 matches")
        for i in p.argsort()[::-1][:3]:
            st.progress(float(p[i]), text=f"{nice(s['classes'][i])}: {p[i]:.1%}")

        a, b = st.columns(2)
        a.image(small, caption="Your photo", width="stretch")
        b.image(picture, caption="Red = where the AI looked", width="stretch")

    st.caption("The model only knows these 10 classes and paddy photos from Tamil Nadu, India. "
               "It will still give an answer for photos of other things.")


def results_page():
    st.title("📊 Model performance")
    st.write("Tested on 1,472 photos that were never used in training.")
    if (HERE / "results.csv").exists():
        st.dataframe(pd.read_csv(HERE / "results.csv"), hide_index=True, width="stretch")
    st.write("Transfer learning gave the biggest improvement. The pretrained CNN and the pretrained "
             "Hybrid perform about the same, so variety and age add little once the CNN is strong.")
    for file, caption in [("confusion_matrix.png", "Confusion matrix of the pretrained Hybrid"),
                          ("gradcam.png", "Grad-CAM examples from the test set")]:
        if (HERE / file).exists():
            st.image(str(HERE / file), caption=caption)


st.navigation([
    st.Page(check_page, title="Check a photo", icon="🌾", default=True),
    st.Page(results_page, title="Model performance", icon="📊"),
]).run()
