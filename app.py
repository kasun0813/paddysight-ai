import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

HERE = Path(__file__).parent
LIMIT = 0.80  # below this confidence, the app says it is not sure

# name: (kind, what it is, first steps)
DISEASES = {
    "bacterial_leaf_blight": ("Bacteria", "Leaf edges turn yellow, then dry out from the tip down.",
        ["Drain the field well", "Avoid too much nitrogen fertiliser", "Keep tools clean between fields"]),
    "bacterial_leaf_streak": ("Bacteria", "Thin, see-through streaks run between the leaf veins and turn brown.",
        ["Drain the field well", "Avoid too much nitrogen fertiliser", "Use clean seed next season"]),
    "bacterial_panicle_blight": ("Bacteria", "Grains turn pale or brown and may stay empty.",
        ["Use clean seed next season", "Avoid too much nitrogen fertiliser", "Do not save seed from this crop"]),
    "blast": ("Fungus", "Diamond-shaped spots with grey centres appear on the leaves.",
        ["Do not let the field dry out", "Avoid too much nitrogen fertiliser", "Choose a resistant variety next season"]),
    "brown_spot": ("Fungus", "Round or oval brown spots appear on the leaves, often where soil is low in nutrients.",
        ["Have the soil tested", "Correct any missing nutrients", "Use clean seed next season"]),
    "dead_heart": ("Insect", "Stem borer larvae feed inside the stem, so the centre shoot dies.",
        ["Remove and destroy dead shoots", "Look for egg masses on the leaves", "Check nearby plants"]),
    "downy_mildew": ("Fungus-like organism", "Leaves show pale patches and may twist. Plants can stay short.",
        ["Remove infected plants", "Improve field drainage", "Use clean seed next season"]),
    "hispa": ("Insect", "Hispa beetles scrape the leaf and leave white streaks.",
        ["Clip and destroy damaged leaf tips", "Avoid too much nitrogen fertiliser", "Check nearby plants for beetles"]),
    "tungro": ("Virus", "Leafhoppers spread this virus. Leaves turn yellow-orange and plants stay short.",
        ["Remove infected plants", "Look for leafhoppers", "Choose a resistant variety next season"]),
    "normal": ("Healthy", "No disease signs were found in this photo.",
        ["Keep checking the field each week", "Take a new photo if spots appear"]),
}

CSS = """<style>
[data-testid="stHeader"]{background:transparent}
[data-testid="stMainBlockContainer"]{padding-top:3.2rem;padding-bottom:2rem;max-width:1400px}
[data-testid="stSidebarLogo"]{height:auto;width:200px;max-width:100%}
[data-testid="stSidebarNavLink"]{padding:.7rem .9rem;margin:.15rem 0;border-radius:12px}
[data-testid="stSidebarNavLink"][aria-current="page"]{background:#0B7A4B}
.hero{position:relative;border-radius:18px;overflow:hidden;height:170px}
.hero>img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;object-position:right bottom}
.hero>div{position:relative;height:100%;display:flex;align-items:center;gap:22px;padding:0 30px}
.hero .badge{flex:none;width:96px;height:96px;border-radius:50%;background:#fff;padding:14px;box-shadow:0 4px 14px rgba(18,48,43,.14)}
.hero .t{font-size:2.6rem;font-weight:800;line-height:1.1;color:#12302B}
.hero .s{font-size:1.1rem;margin-top:6px;color:#2F4A45;max-width:34ch}
@media(min-width:900px){.hero .s{max-width:none}}
@media(max-width:640px){.hero{height:150px}.hero>img:first-child{opacity:.28}.hero .badge{width:60px;height:60px;padding:9px}.hero .t{font-size:1.7rem}.hero .s{font-size:.95rem}.hero>div{padding:0 16px;gap:14px}}
.st-key-form,.st-key-result,[class*="st-key-panel"]{background:#fff;border-radius:18px;padding:22px 24px;box-shadow:0 2px 12px rgba(18,48,43,.07)}
.st-key-form [data-testid="stFileUploaderDropzone"]{border:2px dashed #A9BDBB;background:#FAFCFC;min-height:150px;align-items:center;justify-content:center}
.st-key-form [data-testid="stFileUploaderDropzone"]>*{flex:0 0 auto;width:auto}
.st-key-form [data-testid="stBaseButton-primary"]{height:3.4rem;background:linear-gradient(90deg,#3E9A45,#075E42);border:0}
.st-key-form [data-testid="stBaseButton-primary"] p{font-size:1.1rem;font-weight:700}
.verdict{border-radius:14px;padding:16px 18px}.verdict b{display:block;font-size:1.7rem;line-height:1.15;color:#12302B;margin:2px 0 8px}
.verdict span{display:inline-block;border-radius:99px;padding:3px 12px;font-weight:600;background:#fff}
.st-key-quick{background:#EFF4F8;border-radius:14px;padding:12px 18px}
.promo{border-radius:14px;padding:22px 16px;text-align:center;background:linear-gradient(#2A7050,#164A3A);border:1px solid #2F7A5A;color:#fff}
.promo img{width:52px}.promo b{display:block;font-size:1.05rem;margin:8px 0 6px}
</style>"""


def svg(name):
    data = base64.b64encode((HERE / "assets" / name).read_bytes()).decode()
    return f"data:image/svg+xml;base64,{data}"


def hero(title, text):
    st.html(f"""<div class="hero"><img src="{svg('hero.svg')}" alt=""><div>
      <img class="badge" src="{svg('icon.svg')}" alt="">
      <div><div class="t">{title}</div><div class="s">{text}</div></div></div></div>""")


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
    hero("PaddySight AI", "Upload a paddy photo to check it for 9 common diseases and pests.")
    model, s = load_model()
    left, right = st.columns(2, gap="medium")

    with left, st.container(key="form"):
        st.subheader(":material/photo_camera: Upload paddy photo", anchor=False)
        upload = st.file_uploader("Photo of the plant", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
        samples = sorted((HERE / "samples").glob("*.jpg"))
        choice = None
        if samples and upload is None:
            choice = st.selectbox("Or try a sample", [None, *samples],
                                  format_func=lambda p: "Choose a sample" if p is None else nice(p.stem))
        a, b = st.columns(2, gap="medium")
        variety = a.selectbox(":material/eco: Paddy variety", s["varieties"])
        age = b.slider(":material/calendar_month: Crop age (days)", 45, 82, 60)
        source = upload or choice
        if st.button("Analyze", icon=":material/search:", type="primary", width="stretch"):
            if source is None:
                st.warning("Add a photo first, then press Analyze.")
            else:
                analyze(model, s, source, variety, age)

    with right, st.container(key="result"):
        if "result" in st.session_state:
            show_result(st.session_state.result)
        else:
            st.subheader("Your result will appear here", anchor=False)
            st.write("Use a clear photo taken in daylight, with the damaged part near the middle.")
            st.write("**What it can recognise**")
            st.markdown(" ".join(f":{'green' if c == 'normal' else 'orange'}-badge[{'Healthy' if c == 'normal' else nice(c)}]"
                                 for c in s["classes"]))


def analyze(model, s, source, variety, age):
    try:
        small, info = prepare(Image.open(source), variety, age, s)
    except Exception:
        st.error("This file could not be read. Try another JPG or PNG photo.")
        return
    with st.spinner("Checking the photo..."):
        p, picture = predict_with_heatmap(model, small, info)
    top = [(s["classes"][i], float(p[i])) for i in p.argsort()[::-1][:3]]
    result = {"photo": small, "heatmap": picture, "top": top, "variety": variety, "age": age}
    st.session_state.result = result
    st.session_state.history = [result, *st.session_state.get("history", [])][:20]


def status(r):
    best, sure = r["top"][0]
    if sure < LIMIT:
        return "Not sure", "#FFF3D6", "#8A5A00"
    if best == "normal":
        return "Healthy", "#E2F4E6", "#0B6B3F"
    return "At risk", "#FDE8E8", "#B3261E"


def show_result(r):
    best, sure = r["top"][0]
    label, back, color = status(r)
    kind, about, steps = DISEASES[best]
    left, right = st.columns([5, 6], gap="medium")
    with left:
        view = st.segmented_control("View", ["Photo", "Where it looked"], default="Photo", label_visibility="collapsed")
        st.image(r["heatmap"] if view == "Where it looked" else r["photo"], width="stretch")
        if view == "Where it looked":
            st.caption("Red areas affected the answer most.")
    with right:
        heading = {"Not sure": "Not sure. Closest match", "Healthy": "Result", "At risk": f"Detected ({kind.lower()})"}[label]
        name = "Healthy" if best == "normal" else nice(best)
        st.html(f"""<div class="verdict" style="background:{back}"><div style="color:{color};font-weight:700">{heading}</div>
          <b>{name}</b><span style="color:{color}">Confidence: {sure:.1%}</span></div>""")
        if label == "Not sure":
            st.write("Try a clearer photo, or ask an agriculture officer.")
        else:
            st.markdown(f":green[:material/info:] **About this result**  \n{about}")
            st.markdown(":green[:material/lightbulb:] **What to do first**\n" + "\n".join(f"- {x}" for x in steps))
    with st.container(key="quick"):
        a, b, c = st.columns(3)
        a.markdown(f":green[:material/eco:] Variety  \n**{r['variety']}**")
        b.markdown(f":green[:material/calendar_month:] Age  \n**{r['age']} days**")
        c.markdown(f":green[:material/shield:] Status  \n**{label}**")
    with st.expander("Other possible matches"):
        for n, v in r["top"]:
            st.progress(v, text=f"{'Healthy' if n == 'normal' else nice(n)}: {v:.1%}")
    st.caption("Confirm with an agriculture officer before any treatment.")


def results_page():
    hero("Model performance", "Five models compared on 1,472 photos never used in training.")
    with st.container(key="panel1"):
        a, b, c = st.columns(3)
        a.metric("Correct answers", "94.4%")
        b.metric("Test photos", "1,472")
        c.metric("Weakest class: downy mildew", "73 of 87")
    if (HERE / "results.csv").exists():
        table = pd.read_csv(HERE / "results.csv")
        with st.container(key="panel2"):
            st.subheader("Pretraining made the biggest difference", anchor=False)
            st.write("The pretrained CNN and the pretrained Hybrid perform about the same, so variety and age "
                     "add little once the CNN is strong.")
            left, right = st.columns(2, gap="large")
            left.bar_chart(table, x="Model", y="Test accuracy", horizontal=True, sort=False, height=280)
            right.dataframe(table, hide_index=True, width="stretch")
    for key, file, title in [("panel3", "confusion_matrix.png", "Which diseases get mixed up"),
                             ("panel4", "gradcam.png", "Where the model looked")]:
        if (HERE / file).exists():
            with st.container(key=key):
                st.subheader(title, anchor=False)
                st.image(str(HERE / file), width=760 if key == "panel3" else "stretch")


def history_page():
    hero("History", "Photos you checked in this visit.")
    items = st.session_state.get("history", [])
    with st.container(key="panel5"):
        if not items:
            st.write("No photos yet. Check a photo and it will be listed here.")
            return
        for r in items:
            a, b, c, d = st.columns([1, 3, 2, 2], vertical_alignment="center")
            best, sure = r["top"][0]
            a.image(r["photo"], width=80)
            b.markdown(f"**{'Healthy' if best == 'normal' else nice(best)}**  \n{sure:.1%} confident")
            c.write(f"{r['variety']}, {r['age']} days")
            d.write(status(r)[0])
        st.caption("This list is cleared when you close or refresh the page.")


def about_page():
    hero("About", "A CNN and ANN hybrid model for paddy health.")
    with st.container(key="panel6"):
        st.markdown("""
**How it works.** A CNN (EfficientNetB0) reads the photo. A small ANN reads the paddy variety and crop age.
Both are joined to choose one of 10 classes. Below 80% confidence, the app says it is not sure.

**Limits**
- The training photos come from one area in Tamil Nadu, India. Accuracy elsewhere has not been tested.
- It still gives an answer for photos of other things, so use it only for paddy.
- It is a learning project and does not replace an agriculture officer.

**Data.** [Paddy Doctor: Paddy Disease Classification](https://www.kaggle.com/competitions/paddy-disease-classification)

**Code.** [github.com/kasun0813/paddysight-ai](https://github.com/kasun0813/paddysight-ai)
""")


st.html(CSS)
st.logo(str(HERE / "assets" / "logo.svg"), size="large", icon_image=str(HERE / "assets" / "icon.svg"))
page = st.navigation([
    st.Page(check_page, title="Check a photo", icon=":material/photo_camera:", default=True),
    st.Page(results_page, title="Model performance", icon=":material/bar_chart:"),
    st.Page(history_page, title="History", icon=":material/history:"),
    st.Page(about_page, title="About", icon=":material/info:"),
])
with st.sidebar:
    st.html(f"""<div class="promo"><img src="{svg('icon.svg')}" alt=""><b>Healthy paddy, better tomorrow</b>
      Smart AI for sustainable agriculture</div>""")
    st.caption("© 2026 PaddySight AI")
page.run()
