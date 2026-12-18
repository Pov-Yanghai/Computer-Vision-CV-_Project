
import sys
import time
from pathlib import Path

import streamlit as st
import torch
from PIL import Image

# --------------------------------------------------
# PROJECT PATH
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.sar import SAR
from src.models.sar.tokenizer import Tokenizer
from src.data.preprocessing import load_line_image


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Khmer OCR | ResNet-18",
    page_icon="📝",
    layout="wide",
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CHECKPOINT_PATH = (
    PROJECT_ROOT / "outputs" / "sar_resnet18" / "best.pt"
)


# --------------------------------------------------
# CUSTOM UI
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background: #F5F7FB;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
}

h1, h2, h3 {
    color: #17345C;
}

.header {
    background: white;
    padding: 28px;
    border-radius: 16px;
    border: 1px solid #E4EAF2;
    margin-bottom: 25px;
}

.header h1 {
    margin: 0;
    font-size: 30px;
}

.header p {
    color: #718096;
    margin-top: 8px;
}

.panel {
    background: white;
    padding: 22px;
    border: 1px solid #E4EAF2;
    border-radius: 15px;
    margin-bottom: 18px;
}

.stButton button {
    background: #2457A7;
    color: white;
    border-radius: 9px;
    min-height: 44px;
    font-weight: 600;
}

.stTextArea textarea {
    font-family: "Noto Sans Khmer",
                 "Khmer OS Siemreap",
                 sans-serif !important;
    font-size: 20px !important;
    line-height: 2 !important;
}

.metric-label {
    color: #718096;
    font-size: 13px;
}

.metric-value {
    font-size: 21px;
    font-weight: 700;
    color: #17345C;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MODEL LOADER
# --------------------------------------------------

@st.cache_resource
def load_resnet18_model(checkpoint_string, device_string):

    checkpoint_file = Path(checkpoint_string)

    if not checkpoint_file.exists():
        raise FileNotFoundError(
            f"ResNet-18 checkpoint not found: {checkpoint_file}"
        )

    checkpoint = torch.load(
        checkpoint_file,
        map_location=device_string,
        weights_only=False,
    )

    vocab_path = checkpoint_file.parent / "vocabulary.json"

    if not vocab_path.exists():
        raise FileNotFoundError(
            f"Vocabulary not found: {vocab_path}"
        )

    tokenizer = Tokenizer.load(vocab_path)

    model_config = dict(checkpoint["config"]["model"])

    # Checkpoint already contains trained encoder weights.
    # Do not download ImageNet weights again.
    model_config["pretrained"] = False

    model = SAR(
        len(tokenizer.tokens),
        **model_config,
    ).to(device_string)

    model.load_state_dict(
        checkpoint["model"],
        strict=True,
    )

    model.eval()

    return model, tokenizer, checkpoint


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="header">
    <h1>Khmer Handwriting Recognition</h1>
    <p>
        Advanced handwritten Khmer text recognition
        powered by ImageNet pretrained ResNet-18
        and SAR attention decoder.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("Model Settings")

    st.write("Architecture")
    st.success("ResNet-18 + SAR")

    st.write("Device")

    if DEVICE.type == "cuda":
        st.success(torch.cuda.get_device_name(0))
    else:
        st.info("CPU")

    st.divider()

    st.write("Checkpoint")
    st.code(str(CHECKPOINT_PATH))


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

model = None
tokenizer = None
checkpoint = None
model_error = None

try:

    model, tokenizer, checkpoint = load_resnet18_model(
        str(CHECKPOINT_PATH),
        str(DEVICE),
    )

except Exception as error:
    model_error = str(error)


# --------------------------------------------------
# MODEL STATUS
# --------------------------------------------------

st.subheader("Model Information")

c1, c2, c3 = st.columns(3)

with c1:
    st.metric("Architecture", "ResNet-18 + SAR")

with c2:
    st.metric("Device", DEVICE.type.upper())

with c3:
    st.metric(
        "Model Status",
        "Ready" if model is not None else "Not trained",
    )

if model_error:

    st.warning(
        "The ResNet-18 SAR checkpoint is not available "
        "or could not be loaded."
    )

    st.code(model_error)

    st.info(
        "Train your ResNet-18 SAR model first and save "
        "best.pt and vocabulary.json inside "
        "outputs/sar_resnet18/."
    )


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

st.divider()

left, right = st.columns(
    [1, 1],
    gap="large",
)

with left:

    st.subheader("Upload Image")

    uploaded_file = st.file_uploader(
        "Choose handwritten Khmer image",
        type=["png", "jpg", "jpeg"],
    )

    if uploaded_file:

        image = Image.open(
            uploaded_file
        ).convert("RGB")

        st.image(
            image,
            use_container_width=True,
        )

        st.caption(
            f"Image size: {image.width} × {image.height}"
        )

        recognize = st.button(
            "Recognize Khmer Text",
            type="primary",
            use_container_width=True,
            disabled=model is None,
        )

    else:
        image = None
        recognize = False

        st.info("Upload a handwriting image to begin.")


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

predicted_text = ""
elapsed = None
predicted_count = 0
attention_shape = None

if recognize and image is not None:

    try:

        with st.spinner("Recognizing Khmer handwriting..."):

            import tempfile

            with tempfile.NamedTemporaryFile(
                suffix=".png",
                delete=False,
            ) as temp_file:

                temp_path = Path(temp_file.name)

            try:

                image.save(temp_path)

                image_tensor = load_line_image(
                    temp_path,
                    checkpoint["config"]["data"]["image_height"],
                    checkpoint["config"]["data"]["max_width"],
                )

            finally:

                temp_path.unlink(missing_ok=True)

            image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

            if DEVICE.type == "cuda":
                torch.cuda.synchronize()

            start_time = time.perf_counter()

            with torch.inference_mode():

                predicted_ids, attention = model.predict(
                    image_tensor,
                    checkpoint["config"]["model"][
                        "max_decode_length"
                    ],
                )

            if DEVICE.type == "cuda":
                torch.cuda.synchronize()

            elapsed = time.perf_counter() - start_time

            ids = predicted_ids[0].tolist()

            predicted_count = len(ids)

            predicted_text = tokenizer.decode(ids).strip()

            attention_shape = tuple(attention.shape)

        st.session_state["prediction"] = predicted_text
        st.session_state["elapsed"] = elapsed
        st.session_state["predicted_count"] = predicted_count
        st.session_state["attention_shape"] = attention_shape

        st.success("Recognition completed!")

    except Exception as error:

        st.error(f"Recognition failed: {error}")


# --------------------------------------------------
# RECOGNITION RESULT
# --------------------------------------------------

with right:

    st.subheader("Recognition Result")

    result = st.session_state.get("prediction", "")

    recognized_text = st.text_area(
        "Predicted Khmer Text",
        value=result,
        height=230,
        placeholder="Recognized Khmer text will appear here...",
    )

    if recognized_text:

        st.download_button(
            "Download Text",
            data=recognized_text,
            file_name="khmer_prediction.txt",
            mime="text/plain",
            use_container_width=True,
        )


# --------------------------------------------------
# PERFORMANCE
# --------------------------------------------------

st.divider()

st.subheader("Recognition Performance")

m1, m2, m3, m4 = st.columns(4)

with m1:
    value = st.session_state.get("elapsed")
    st.metric(
        "Inference Time",
        f"{value:.3f} sec" if value is not None else "—",
    )

with m2:
    st.metric(
        "Vocabulary Size",
        len(tokenizer.tokens) if tokenizer else "—",
    )

with m3:
    st.metric(
        "Predicted Tokens",
        st.session_state.get("predicted_count", 0),
    )

with m4:
    cer = checkpoint.get("best_cer") if checkpoint else None
    st.metric(
        "Validation CER",
        f"{cer:.4f}" if cer is not None else "—",
    )


# --------------------------------------------------
# TECHNICAL INFORMATION
# --------------------------------------------------

with st.expander("Technical Diagnostics"):

    st.write("Device:", DEVICE)

    if checkpoint:

        st.write(
            "Checkpoint epoch:",
            checkpoint.get("epoch", "Unknown"),
        )

        st.write(
            "Best validation CER:",
            checkpoint.get("best_cer", "Unknown"),
        )

    st.write(
        "Attention shape:",
        st.session_state.get("attention_shape"),
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    "<center>Khmer OCR | ResNet-18 + SAR | PyTorch</center>",
    unsafe_allow_html=True,
)
