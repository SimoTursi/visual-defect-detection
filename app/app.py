"""The app: choose a product, pick or upload a photo, see the verdict and the suspicious area.

Run with: make app
"""

import math
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from src.config import CATEGORIES, REPORTS_DIR
from src.inspector import Inspection, Inspector, Settings, load_settings

EXAMPLES_DIR = Path(__file__).parent / "examples"
# For each product: button text, file, and what is really true about that part.
EXAMPLES = {
    "bottle": (
        ("Dirty bottle", "bottle_contamination.png", "This bottle really is contaminated."),
        ("Good bottle", "bottle_good.png", "This bottle really is good."),
    ),
    "pill": (
        ("Pill with a stuck fragment", "pill_contamination.png", "This pill really is defective."),
        ("Good pill", "pill_good.png", "This pill really is good."),
        (
            "Chipped pill",
            "pill_chipped.png",
            "This pill really is chipped, at the top right. The model misses it: "
            "chipped edges are its most common mistake.",
        ),
    ),
    "capsule": (
        ("Cracked capsule", "capsule_crack.png", "This capsule really is cracked."),
        ("Good capsule", "capsule_good.png", "This capsule really is good."),
    ),
}
DATASET = "https://www.mvtec.com/company/research/datasets/mvtec-ad"
STYLE = """
<style>
.verdict { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
           gap: 0.5rem 2rem; padding: 1.4rem 1.8rem; border-radius: 2px; }
.verdict.passes { background: #CFD6E6; color: #0F1115; }
.verdict.alarm { background: #1F5EFF; color: #FFFFFF; }
.verdict strong { font-size: 2.4rem; line-height: 1.15; font-weight: 600; }
.verdict .score { font-size: 1.1rem; line-height: 1.4; }
.verdict .score b { display: block; font-size: 4.5rem; line-height: 1; font-weight: 600; }
.compare { display: grid; grid-template-columns: max-content 1fr; column-gap: 1.2rem;
           color: #0F1115; font-size: 1.1rem; }
.compare .names { padding-top: 2.2rem; line-height: 2.4rem; }
.compare .plot { position: relative; height: 8.8rem; margin-right: 0.5rem; }
.compare .plot div { position: absolute; }
.compare .row { left: 0; right: 0; height: 1px; background: #CFD6E6; }
.compare .row.good, .compare .dot.good { top: 3.4rem; }
.compare .row.defective, .compare .dot.defective { top: 5.8rem; }
.compare .dot { width: 11px; height: 11px; margin: -5px 0 0 -5px; border-radius: 50%;
                background: #2B2F3A; opacity: 0.55; }
.compare .limit { top: 2.2rem; height: 5rem; border-left: 2px dashed #0F1115; }
.compare .limit-name { top: 7.3rem; white-space: nowrap; }
.compare .here { top: 1.6rem; height: 5.6rem; width: 3px; margin-left: -1px; }
.compare .here-name { top: 0; padding: 0.1rem 0.6rem; color: #FFFFFF; font-weight: 600;
                      white-space: nowrap; border-radius: 2px; }
</style>
"""


@st.cache_resource(show_spinner="Loading the model. The first time takes a little longer.")
def get_inspector() -> Inspector:
    return Inspector()


@st.cache_data
def get_settings(product: str) -> Settings:
    return load_settings(product)


@st.cache_data
def track_record(product: str) -> dict[str, tuple[int, int]]:
    """How the model did on this product in the final test: alarms and parts of each kind."""
    table = pd.read_csv(REPORTS_DIR / "final_predictions.csv")
    table = table[(table["model"] == "patchcore") & (table["category"] == product)]
    groups = {"defective": table[table["label"] == 1], "good": table[table["label"] == 0]}
    return {kind: (int(rows["alarm"].sum()), len(rows)) for kind, rows in groups.items()}


def score_text(ratio: float) -> str:
    """The score on a simple scale, where the alarm is always at 100."""
    score = 100 * ratio
    if abs(score - 100) >= 1:
        return f"{score:.0f}"
    # Very close to 100, round away from it, so the number never contradicts the verdict.
    return f"{(math.ceil(score * 10) if ratio > 1 else math.floor(score * 10)) / 10:g}"


def verdict_html(result: Inspection) -> str:
    kind, words = ("alarm", "Check this part") if result.alarm else ("passes", "This part passes")
    return (
        f'<div class="verdict {kind}"><strong>{words}</strong>'
        f'<div class="score"><b>{score_text(result.ratio)}</b>Alarm above 100</div></div>'
    )


def comparison_html(ratio: float, settings: Settings) -> str:
    """Two rows of dots, good and defective validation parts, and a line for this part."""
    known = settings.good_ratios + settings.defective_ratios
    low, high = min(known) - 0.05, max(known) + 0.05

    def place(value: float) -> float:
        return round(100 * min(max((value - low) / (high - low), 0), 1), 2)

    limit, here = place(1), place(ratio)
    dots = "".join(
        f'<div class="dot {kind}" style="left:{place(value)}%"></div>'
        for kind, values in (
            ("good", settings.good_ratios),
            ("defective", settings.defective_ratios),
        )
        for value in values
    )
    colour = "#1F5EFF" if ratio > 1 else "#0F1115"  # blue only for alarms
    # The label stays inside the page: on the right half it hangs to the left of the line.
    side = f"left:{here}%" if here < 50 else f"right:{100 - here:.2f}%"
    position = "above" if ratio > 1 else "below"
    return (
        '<div class="compare" role="img" aria-label="Compared with known good and defective '
        f'parts, this part is {position} the alarm level">'
        '<div class="names">Good<br>Defective</div><div class="plot">'
        f'<div class="row good"></div><div class="row defective"></div>{dots}'
        f'<div class="limit" style="left:{limit}%"></div>'
        f'<div class="limit-name" style="left:{limit}%">Alarm above 100</div>'
        f'<div class="here" style="left:{here}%;background:{colour}"></div>'
        f'<div class="here-name" style="{side};background:{colour}">'
        f"This part: {score_text(ratio)}</div></div></div>"
    )


def choose_photo() -> tuple[str, Image.Image | None, str]:
    """The sidebar: product, then an example or the user's own photo."""
    with st.sidebar:
        product = st.radio("Product", CATEGORIES, format_func=str.capitalize, key="product")
        examples = {name: (file, truth) for name, file, truth in EXAMPLES[product]}
        example = st.radio("Example photo", list(examples), key=f"example_{product}")
        upload = st.file_uploader(
            f"Or upload your own {product} photo",
            type=["png", "jpg", "jpeg"],
            key=f"upload_{product}",
            max_upload_size=20,
        )
        st.caption("Your photo is checked on this computer. The app does not save it.")
    if upload is None:
        file, truth = examples[example]
        return product, Image.open(EXAMPLES_DIR / file), truth
    try:
        photo = Image.open(upload)
        photo.load()
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        return product, None, ""
    return product, photo, ""


def show_result(product: str, result: Inspection, settings: Settings, truth: str) -> None:
    st.html(verdict_html(result))
    st.markdown("The score is how unusual the strangest spot is. Good parts are usually under 100.")
    if truth:
        st.markdown(truth)
    if result.unfamiliar:
        st.warning(
            f"This photo is very different from every {product} the model knows. "
            f"Check that it shows a {product}, seen from the same side as in the examples."
        )
    if result.cropped:
        st.info("The photo is not square, so only its central part was checked.")
    left, right = st.columns(2)
    left.image(result.photo, caption="Photo", width="stretch", alt=f"The {product} photo")
    right.image(
        result.overlay,
        caption="What looks unusual: more blue, more unusual",
        width="stretch",
        alt=f"The same {product} in grey, with unusual areas in blue",
    )
    st.subheader("Compared with parts we already know")
    st.html(comparison_html(result.ratio, settings))
    st.caption(
        f"Each dot is a {product} from the validation photos: {len(settings.good_ratios)} good "
        f"and {len(settings.defective_ratios)} defective. Further right means more unusual."
    )


def show_track_record(product: str) -> None:
    st.subheader("How often the model is right")
    record = track_record(product)
    names = {
        "defective": f"Defective {product}s caught",
        "good": f"Good {product}s stopped by mistake",
    }
    for column, (kind, name) in zip(st.columns(2), names.items(), strict=True):
        alarms, parts = record[kind]
        column.metric(name, f"{100 * alarms / parts:.0f}%")
        column.markdown(f"{alarms} of {parts} in the final test")
    st.markdown(
        f"Only {record['good'][1]} good {product}s were tested, so the second number is a rough "
        "estimate. All photos had a fixed camera, clean light and aligned parts: photos taken in "
        "another way will often raise a false alarm. The model helps a person decide, it does "
        "not replace them."
    )


def main() -> None:
    st.set_page_config(page_title="Defect check", page_icon=":material/search:", layout="centered")
    st.html(STYLE)
    product, photo, truth = choose_photo()
    st.title("Is this part good?")
    st.markdown(
        f"The model has only seen photos of good {product}s. "
        "It marks whatever does not look like them."
    )
    if photo is None:
        st.error("This file cannot be read as a photo. Upload a PNG or JPG image.")
        return
    settings = get_settings(product)
    try:
        result = get_inspector().inspect(photo, product, settings)
    except FileNotFoundError:
        st.error(
            f"The model for {product}s is not on this computer yet. In the project folder, run "
            f"`make data`, then `make patchcore CATEGORY={product}`, and reload this page."
        )
        return
    show_result(product, result, settings, truth)
    show_track_record(product)
    st.caption(
        f"Example photos from [MVTec AD]({DATASET}), Bergmann et al., CC BY-NC-SA 4.0, shared "
        "under the same licence. Non-commercial project."
    )


main()
