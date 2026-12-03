"""Educational demo: pick a held-out MRI slice, see the model's predicted dataset label, then reveal the true one.

Run: streamlit run app/streamlit_app.py
"""
import json
import random
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from braintumour.config import CHECKPOINTS, DISPLAY_NAMES, REPORTS  # noqa: E402
from braintumour.data import resolve_data_dir  # noqa: E402
from braintumour.examples import filter_examples, has_outcomes, load_examples  # noqa: E402
from braintumour.inference import Predictor  # noqa: E402
from braintumour.transforms import load_image  # noqa: E402

st.set_page_config(page_title="Brain MRI classifier — educational demo", page_icon="🧠", layout="wide")


@st.cache_resource
def get_predictor(path: str):
    return Predictor(path, device="cpu")


def get_examples() -> pd.DataFrame:
    return load_examples()


def main():
    st.markdown(
        '<span style="display:inline-block;padding:3px 10px;border-radius:999px;background:rgba(105,65,217,.16);'
        'border:1px solid rgba(189,167,255,.35);color:#bda7ff;font-size:0.8rem;font-weight:600">Educational demo</span>',
        unsafe_allow_html=True,
    )
    st.title("Brain MRI slice classifier")
    st.caption(
        "Not a medical device. The model only chooses between four dataset labels (glioma, meningioma, pituitary "
        "tumour, no tumour), even for images it was never meant to see. The main website is the React app "
        "(`uvicorn braintumour.api:app`); this Streamlit screen is kept as an alternative."
    )

    ckpt_path = CHECKPOINTS / "selected.pt"
    if not ckpt_path.exists():
        st.error(
            "**Setup needed: no trained model was found at `checkpoints/selected.pt`.**\n\n"
            "Checkpoints are kept out of Git. To create one, run from the repository root:\n\n"
            "```bash\npython scripts/audit.py\npython scripts/make_splits.py\n"
            "python scripts/train.py --arch cnn\npython scripts/train.py --arch resnet18\n"
            "python scripts/train.py --select\n```\n"
            "Alternatively, unzip `outputs.zip` from the Kaggle notebook into the repository root. Then reload this page."
        )
        st.stop()
    try:
        data_dir = resolve_data_dir()
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

    predictor = get_predictor(str(ckpt_path))
    examples = get_examples()

    with st.sidebar:
        st.header("Pick a held-out slice")
        st.caption("Images come from the test split only. The model never saw them during training or model selection.")
        has_outcome = has_outcomes(examples)
        options = ["All test images"]
        if has_outcome:
            options += ["Model was correct", "Model was wrong"]
        which = st.radio("Show", options, help="Outcomes come from the recorded test evaluation.")
        pool = filter_examples(examples, {"Model was correct": "correct", "Model was wrong": "incorrect"}.get(which, "all"))
        names = sorted(pool.example_id.tolist())
        if "pick" not in st.session_state or st.session_state.pick not in names:
            st.session_state.pick = names[0] if names else None
        if st.button("🎲 Random slice", width="stretch") and names:
            st.session_state.pick = random.choice(names)
        st.selectbox("Or choose an example", names, key="pick",
                     help="Neutral IDs. They do not reveal the dataset label.")
        st.caption(f"{len(names)} images in this view.")

    example_id = st.session_state.pick
    if example_id is None:
        st.info("No images in this view.")
        st.stop()
    # Hide the revealed label again whenever the selected example changes.
    if st.session_state.get("shown_example") != example_id:
        st.session_state.shown_example = example_id
        st.session_state.revealed = False
    row = examples.loc[example_id]
    image = load_image(Path(data_dir) / row.rel_path)
    result = predictor.predict_image(image)  # live CPU inference with the saved preprocessing

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.image(image, caption=example_id, width="stretch")
    with right:
        st.subheader("Model prediction")
        st.markdown(f"### {DISPLAY_NAMES[result['label']]}")
        st.caption("Softmax scores over the four dataset labels. These are not calibrated probabilities of disease.")
        for c, p in sorted(result["probs"].items(), key=lambda kv: -kv[1]):
            st.progress(float(p), text=f"{DISPLAY_NAMES[c]} — {p:.1%}")

        st.divider()
        if st.button("Reveal dataset label", type="primary", key="reveal_btn"):
            st.session_state.revealed = True
        if st.session_state.revealed:
            truth = row["label"]
            if truth == result["label"]:
                st.success(f"Dataset label: **{DISPLAY_NAMES[truth]}**. The prediction matches.")
            else:
                st.error(f"Dataset label: **{DISPLAY_NAMES[truth]}**. The prediction does not match.")

    with st.expander("About this model"):
        ck = predictor.ckpt
        st.markdown(
            f"- Architecture: `{ck['arch']}`. It was chosen by validation macro-F1 "
            f"({ck['extra'].get('val_macro_f1', float('nan')):.3f}).\n"
            f"- Preprocessing: RGB, resized to {ck['preprocess']['image_size']}×{ck['preprocess']['image_size']}, "
            "ImageNet normalisation. These are the settings saved in the checkpoint and used in evaluation.\n"
            f"- Inference runs on CPU."
        )
        m = REPORTS / "test_metrics.json"
        if m.exists():
            t = json.loads(m.read_text())["test"]
            st.markdown(f"- Held-out test set (n={t['n']}): accuracy **{t['accuracy']:.3f}**, "
                        f"macro-F1 **{t['macro_f1']:.3f}**. See `reports/evaluation.md`.")
        st.markdown("- These are image-level results. The dataset has no patient IDs, so slices from one patient may "
                    "appear in both training and test.")


main()
