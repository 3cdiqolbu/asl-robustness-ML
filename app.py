import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image, UnidentifiedImageError
from scipy.ndimage import gaussian_filter
from skimage.feature import hog, local_binary_pattern

# =============================================================================
# 1. KONFIGURASI HALAMAN & KONSTANTA
# =============================================================================
st.set_page_config(
    page_title="ASL Static Robustness Lab (HOG-LBP-SVM)",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded",
)

SEED = 42
IMAGE_SHAPE = (28, 28)
LABELS = np.array([i for i in range(26) if i not in (9, 25)], dtype=np.int32)
CONDITIONS = ("normal", "blur", "redup", "terang", "noise")
CONDITION_LABELS = {
    "normal": "Normal (Asli)",
    "blur": "Gaussian Blur (σ = 1.0)",
    "redup": "Redup (×0.65)",
    "terang": "Terang (×1.25)",
    "noise": "Gaussian Noise (σ = 0.06)",
}

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
RESULTS_DIR = BASE_DIR / "results"
CODE_OCEAN_DOI = "10.24433/CO.7997775.v1"
CODE_OCEAN_URL = "https://doi.org/10.24433/CO.7997775.v1"

MODEL_SPECS = {
    "S1": {
        "name": "S1 (HOG)",
        "feature": "HOG",
        "file": "model_S1_hog_svm.joblib",
        "dims": 1296,
        "c_val": 10.0,
        "desc": "Kontur & gradien orientasi (1.296 fitur)",
    },
    "S2": {
        "name": "S2 (LBP)",
        "feature": "LBP",
        "file": "model_S2_lbp_svm.joblib",
        "dims": 160,
        "c_val": 1.0,
        "desc": "Tekstur lokal uniform grid 4×4 (160 fitur)",
    },
    "S3": {
        "name": "S3 (HOG+LBP)",
        "feature": "HOG+LBP",
        "file": "model_S3_hog_lbp_svm.joblib",
        "dims": 1456,
        "c_val": 0.1,
        "desc": "Fusi bentuk + tekstur — Model Terbaik (1.456 fitur)",
    },
    "S4": {
        "name": "S4 (HOG+LBP+PCA)",
        "feature": "HOG+LBP+PCA",
        "file": "model_S4_hog_lbp_pca_svm.joblib",
        "dims": 433,
        "c_val": 0.1,
        "desc": "Fusi + reduksi dimensi PCA 95% (433 komponen)",
    },
}

# Fallback metrik dari hasil verifikasi Code Ocean (evaluation_metrics.txt)
FALLBACK_METRICS = pd.DataFrame(
    [
        # S1
        {"skenario": "S1", "fitur": "HOG", "kondisi": "normal", "akurasi": 0.8851, "macro_f1": 0.8818, "macro_precision": 0.8822, "macro_recall": 0.8895, "macro_auc_ovr": 0.9881},
        {"skenario": "S1", "fitur": "HOG", "kondisi": "blur", "akurasi": 0.7967, "macro_f1": 0.7860, "macro_precision": 0.7983, "macro_recall": 0.7972, "macro_auc_ovr": np.nan},
        {"skenario": "S1", "fitur": "HOG", "kondisi": "redup", "akurasi": 0.8773, "macro_f1": 0.8682, "macro_precision": 0.8712, "macro_recall": 0.8801, "macro_auc_ovr": np.nan},
        {"skenario": "S1", "fitur": "HOG", "kondisi": "terang", "akurasi": 0.8239, "macro_f1": 0.8180, "macro_precision": 0.8171, "macro_recall": 0.8281, "macro_auc_ovr": np.nan},
        {"skenario": "S1", "fitur": "HOG", "kondisi": "noise", "akurasi": 0.3701, "macro_f1": 0.3515, "macro_precision": 0.5191, "macro_recall": 0.3587, "macro_auc_ovr": np.nan},
        # S2
        {"skenario": "S2", "fitur": "LBP", "kondisi": "normal", "akurasi": 0.6698, "macro_f1": 0.6521, "macro_precision": 0.6551, "macro_recall": 0.6600, "macro_auc_ovr": 0.9562},
        {"skenario": "S2", "fitur": "LBP", "kondisi": "blur", "akurasi": 0.3035, "macro_f1": 0.2925, "macro_precision": 0.4187, "macro_recall": 0.3135, "macro_auc_ovr": np.nan},
        {"skenario": "S2", "fitur": "LBP", "kondisi": "redup", "akurasi": 0.6319, "macro_f1": 0.6178, "macro_precision": 0.6470, "macro_recall": 0.6205, "macro_auc_ovr": np.nan},
        {"skenario": "S2", "fitur": "LBP", "kondisi": "terang", "akurasi": 0.5305, "macro_f1": 0.5152, "macro_precision": 0.5296, "macro_recall": 0.5169, "macro_auc_ovr": np.nan},
        {"skenario": "S2", "fitur": "LBP", "kondisi": "noise", "akurasi": 0.0474, "macro_f1": 0.0212, "macro_precision": 0.0856, "macro_recall": 0.0624, "macro_auc_ovr": np.nan},
        # S3
        {"skenario": "S3", "fitur": "HOG+LBP", "kondisi": "normal", "akurasi": 0.9017, "macro_f1": 0.8973, "macro_precision": 0.8979, "macro_recall": 0.9052, "macro_auc_ovr": 0.9923},
        {"skenario": "S3", "fitur": "HOG+LBP", "kondisi": "blur", "akurasi": 0.8253, "macro_f1": 0.8192, "macro_precision": np.nan, "macro_recall": np.nan, "macro_auc_ovr": np.nan},
        {"skenario": "S3", "fitur": "HOG+LBP", "kondisi": "redup", "akurasi": 0.8956, "macro_f1": 0.8899, "macro_precision": np.nan, "macro_recall": np.nan, "macro_auc_ovr": np.nan},
        {"skenario": "S3", "fitur": "HOG+LBP", "kondisi": "terang", "akurasi": 0.8463, "macro_f1": 0.8394, "macro_precision": np.nan, "macro_recall": np.nan, "macro_auc_ovr": np.nan},
        {"skenario": "S3", "fitur": "HOG+LBP", "kondisi": "noise", "akurasi": 0.3404, "macro_f1": 0.3255, "macro_precision": np.nan, "macro_recall": np.nan, "macro_auc_ovr": np.nan},
        # S4
        {"skenario": "S4", "fitur": "HOG+LBP+PCA", "kondisi": "normal", "akurasi": 0.8865, "macro_f1": 0.8795, "macro_precision": 0.8827, "macro_recall": 0.8840, "macro_auc_ovr": 0.9876},
        {"skenario": "S4", "fitur": "HOG+LBP+PCA", "kondisi": "blur", "akurasi": 0.7773, "macro_f1": 0.7678, "macro_precision": np.nan, "macro_recall": np.nan, "macro_auc_ovr": np.nan},
        {"skenario": "S4", "fitur": "HOG+LBP+PCA", "kondisi": "redup", "akurasi": 0.8852, "macro_f1": 0.8774, "macro_precision": np.nan, "macro_recall": np.nan, "macro_auc_ovr": np.nan},
        {"skenario": "S4", "fitur": "HOG+LBP+PCA", "kondisi": "terang", "akurasi": 0.8348, "macro_f1": 0.8275, "macro_precision": np.nan, "macro_recall": np.nan, "macro_auc_ovr": np.nan},
        {"skenario": "S4", "fitur": "HOG+LBP+PCA", "kondisi": "noise", "akurasi": 0.3583, "macro_f1": 0.3365, "macro_precision": np.nan, "macro_recall": np.nan, "macro_auc_ovr": np.nan},
    ]
)


# =============================================================================
# 2. UTILITAS PEMUATAN ARTEFAK (CACHE)
# =============================================================================
def find_file(filename: str, preferred_dirs: list[Path]) -> Path | None:
    for d in preferred_dirs:
        p = d / filename
        if p.is_file():
            return p
    return None


@st.cache_data
def load_letter_map() -> dict[int, str]:
    path = find_file("class_labels.json", [ARTIFACTS_DIR, BASE_DIR])
    if path is not None:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {int(k): str(v) for k, v in raw.items()}
    return {int(i): chr(ord("A") + int(i)) for i in LABELS}


@st.cache_resource
def load_models() -> tuple[dict, dict[str, float]]:
    models = {}
    sizes_kb = {}
    for sid, spec in MODEL_SPECS.items():
        path = find_file(spec["file"], [ARTIFACTS_DIR, BASE_DIR])
        if path is not None:
            models[sid] = joblib.load(path)
            sizes_kb[sid] = path.stat().st_size / 1024.0
    return models, sizes_kb


@st.cache_data
def load_sample_dataset() -> pd.DataFrame | None:
    path = find_file("sample_asl.csv", [ARTIFACTS_DIR, BASE_DIR])
    if path is None:
        return None
    return pd.read_csv(path, dtype=np.uint8)


@st.cache_data
def load_eval_metrics() -> tuple[pd.DataFrame, str]:
    path = find_file("evaluation_metrics.csv", [RESULTS_DIR, BASE_DIR])
    if path is not None:
        return pd.read_csv(path), f"CSV Resmi ({path.name})"
    path_alt = find_file("PERBANDINGAN_S1_S2_S3_S4.csv", [RESULTS_DIR, BASE_DIR])
    if path_alt is not None:
        return pd.read_csv(path_alt), f"CSV Perbandingan ({path_alt.name})"
    return FALLBACK_METRICS.copy(), "Ringkasan Verifikasi Code Ocean"


@st.cache_data
def load_classification_report(scenario: str) -> pd.DataFrame | None:
    path = find_file(f"classification_report_{scenario}_normal.csv", [RESULTS_DIR, BASE_DIR])
    if path is None:
        return None
    return pd.read_csv(path, index_col=0)


# =============================================================================
# 3. FUNGSI PRAPROSES, GANGGUAN, & EKSTRAKSI FITUR (SINKRON DENGAN test.py)
# =============================================================================
def apply_degradation(
    img_u8: np.ndarray,
    condition: str,
    blur_sigma: float = 1.0,
    brightness_factor: float = 1.0,
    noise_sigma: float = 0.06,
) -> np.ndarray:
    if condition == "normal":
        return img_u8.copy()
    x = img_u8.astype(np.float32) / 255.0
    if condition == "blur":
        x = gaussian_filter(x, sigma=blur_sigma, mode="reflect")
    elif condition in ("redup", "terang"):
        x = x * brightness_factor
    elif condition == "noise":
        rng = np.random.default_rng(SEED)
        x = x + rng.normal(0.0, noise_sigma, size=x.shape).astype(np.float32)
    return np.rint(np.clip(x, 0.0, 1.0) * 255.0).astype(np.uint8)


def extract_hog_with_vis(im: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vec, vis = hog(
        im.astype(np.float32) / 255.0,
        orientations=9,
        pixels_per_cell=(4, 4),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
        visualize=True,
    )
    return vec.astype(np.float32, copy=False), vis


def extract_lbp_with_vis(im: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lbp_map = local_binary_pattern(im.astype(np.uint8, copy=False), P=8, R=1, method="uniform")
    parts = []
    for y in range(0, 28, 7):
        for x in range(0, 28, 7):
            tile = lbp_map[y : y + 7, x : x + 7].astype(np.int32)
            hist = np.bincount(tile.ravel(), minlength=10)[:10].astype(np.float32)
            hist /= max(1, tile.size)
            parts.append(hist)
    return np.concatenate(parts).astype(np.float32, copy=False), lbp_map


def preprocess_uploaded_image(uploaded_file, center_crop: bool = True) -> tuple[np.ndarray, tuple[int, int]]:
    try:
        pil_img = Image.open(uploaded_file)
        pil_img.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Berkas yang diunggah bukan gambar valid atau rusak.") from exc

    orig_size = pil_img.size
    gray = pil_img.convert("L")
    if center_crop and gray.width != gray.height:
        side = min(gray.width, gray.height)
        left = (gray.width - side) // 2
        top = (gray.height - side) // 2
        gray = gray.crop((left, top, left + side, top + side))

    resized = gray.resize(IMAGE_SHAPE, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.uint8)
    if arr.shape != IMAGE_SHAPE:
        raise ValueError(f"Gagal mengubah ukuran gambar ke 28×28 (hasil: {arr.shape}).")
    return arr, orig_size


def run_multi_model_inference(
    img_u8: np.ndarray,
    models: dict,
    selected_sids: list[str],
    letter_map: dict[int, str],
    true_label: int | None = None,
) -> tuple[pd.DataFrame, dict, np.ndarray, np.ndarray]:
    t0 = time.perf_counter()
    hog_vec, hog_vis = extract_hog_with_vis(img_u8)
    t_hog = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    lbp_vec, lbp_vis = extract_lbp_with_vis(img_u8)
    t_lbp = (time.perf_counter() - t0) * 1000.0

    fusion_vec = np.concatenate((hog_vec, lbp_vec)).reshape(1, -1)
    feat_inputs = {
        "S1": (hog_vec.reshape(1, -1), t_hog),
        "S2": (lbp_vec.reshape(1, -1), t_lbp),
        "S3": (fusion_vec, t_hog + t_lbp),
        "S4": (fusion_vec, t_hog + t_lbp),
    }

    rows = []
    top3_details = {}

    for sid in selected_sids:
        if sid not in models:
            continue
        model = models[sid]
        X_in, t_ext_ms = feat_inputs[sid]

        t0 = time.perf_counter()
        scores = model.decision_function(X_in)[0]
        t_pred_ms = (time.perf_counter() - t0) * 1000.0

        classes = model.named_steps["svm"].classes_
        order = np.argsort(scores)[::-1]
        pred_cls = int(classes[order[0]])
        pred_letter = letter_map[pred_cls]
        top1_score = float(scores[order[0]])
        margin_gap = float(scores[order[0]] - scores[order[1]])

        status = "—"
        if true_label is not None:
            status = "✅ Benar" if pred_cls == true_label else "❌ Salah"

        rows.append(
            {
                "Skenario": MODEL_SPECS[sid]["name"],
                "Prediksi": pred_letter,
                "Status": status,
                "Margin Top-1": round(top1_score, 3),
                "Gap Top-1 vs 2": round(margin_gap, 3),
                "Ekstraksi (ms)": round(t_ext_ms, 2),
                "Prediksi (ms)": round(t_pred_ms, 2),
                "Total (ms)": round(t_ext_ms + t_pred_ms, 2),
            }
        )

        top3_details[sid] = [
            {"Huruf": letter_map[int(classes[idx])], "Skor Margin": float(scores[idx])}
            for idx in order[:3]
        ]

    return pd.DataFrame(rows), top3_details, hog_vis, lbp_vis


# =============================================================================
# 4. INISIALISASI DATA & SIDEBAR GLOBAL
# =============================================================================
letter_map = load_letter_map()
models, model_sizes_kb = load_models()
sample_df = load_sample_dataset()
eval_df, eval_source = load_eval_metrics()

with st.sidebar:
    st.title("🤟 ASL Robustness Lab")
    st.caption("Klasifikasi 24 Alfabet ASL Statis (HOG, LBP, PCA + Linear SVM)")

    st.divider()
    st.subheader("⚙️ Model Aktif (Tab 1)")
    available_sids = list(models.keys())
    selected_sids = st.multiselect(
        "Pilih skenario yang dibandingkan:",
        options=available_sids,
        default=available_sids,
        format_func=lambda s: MODEL_SPECS[s]["name"],
    )

    st.divider()
    st.subheader("📌 Ruang Lingkup Model")
    st.info(
        "- **Dataset:** Sign Language MNIST (28×28 *grayscale*)\n"
        "- **Kelas:** 24 huruf statis **A–Y** (*tanpa J & Z*)\n"
        "- **Model Utama:** **S3 (HOG + LBP + Linear SVM)**\n"
        "- **Batasan:** Citra tangan terpotong statis, bukan penerjemah *webcam* real-time."
    )

    asl_ref_img = find_file("american_sign_language.png", [BASE_DIR, ARTIFACTS_DIR])
    if asl_ref_img is not None:
        with st.expander("📖 Panduan Alfabet ASL"):
            st.image(str(asl_ref_img), caption="Referensi Gestur Alfabet ASL", use_container_width=True)

    st.divider()
    st.caption(
        "**Tim Peneliti (Informatika UMM):**\n"
        "• Tricahyo Diqolbu\n"
        "• M. Rayhan Shaffarukhan Alkamaly\n"
        "• Reva Trisdianto\n"
        "• Pembimbing: Agus Eko Minarno"
    )

# =============================================================================
# 5. HEADER & TABS UTAMA
# =============================================================================
st.title("🤟 ASL Static Robustness Lab & Model Comparison Dashboard")
st.markdown(
    "Evaluasi interaktif ketahanan kombinasi fitur **HOG** dan **LBP** pada **Linear SVM** "
    "terhadap lima variasi kualitas gambar (*Normal, Blur, Redup, Terang, dan Noise*)."
)

if not models:
    st.error(
        "Berkas model `.joblib` tidak ditemukan di folder `artifacts/`. "
        "Pastikan keempat model `model_S1..S4*.joblib` sudah berada di dalam folder `artifacts/`."
    )
    st.stop()

tab1, tab2, tab3 = st.tabs(
    [
        "🧪 Uji Coba Interaktif & Simulasi Gangguan",
        "📊 Dashboard Evaluasi & Ketahanan (S1–S4)",
        "ℹ️ Metodologi & Reproduksibilitas",
    ]
)

# =============================================================================
# TAB 1: INTERACTIVE ROBUSTNESS LAB
# =============================================================================
with tab1:
    if not selected_sids:
        st.warning("Pilih minimal satu skenario model pada Sidebar untuk menjalankan prediksi.")
    else:
        ctrl_col1, ctrl_col2 = st.columns([1.1, 1.2], gap="large")

        input_img = None
        true_label = None
        input_caption = ""

        with ctrl_col1:
            st.subheader("1. Pilih Masukan Citra")
            input_mode = st.radio(
                "Sumber gambar:",
                options=["Sampel Data Uji Resmi (28×28)", "Unggah Gambar Sendiri (PNG/JPG)"],
                horizontal=True,
            )

            if input_mode == "Sampel Data Uji Resmi (28×28)":
                if sample_df is None:
                    st.error("File `artifacts/sample_asl.csv` tidak ditemukan.")
                else:
                    preset_col1, preset_col2, preset_col3, preset_col4 = st.columns(4)
                    if "selected_letter" not in st.session_state:
                        st.session_state["selected_letter"] = "M"
                    if preset_col1.button("Huruf A (Mudah)", use_container_width=True):
                        st.session_state["selected_letter"] = "A"
                    if preset_col2.button("Huruf M (Sulit)", use_container_width=True):
                        st.session_state["selected_letter"] = "M"
                    if preset_col3.button("Huruf N (Sulit)", use_container_width=True):
                        st.session_state["selected_letter"] = "N"
                    if preset_col4.button("Huruf V (Sulit)", use_container_width=True):
                        st.session_state["selected_letter"] = "V"

                    available_letters = [letter_map[int(lbl)] for lbl in sample_df["label"].tolist()]
                    default_idx = (
                        available_letters.index(st.session_state["selected_letter"])
                        if st.session_state["selected_letter"] in available_letters
                        else 0
                    )
                    chosen_letter = st.selectbox(
                        "Pilih huruf ASL dari data uji resmi:",
                        options=available_letters,
                        index=default_idx,
                    )
                    st.session_state["selected_letter"] = chosen_letter

                    row_idx = available_letters.index(chosen_letter)
                    row_data = sample_df.iloc[row_idx]
                    true_label = int(row_data["label"])
                    input_img = row_data.drop(labels=["label"]).to_numpy(dtype=np.uint8).reshape(IMAGE_SHAPE)
                    input_caption = f"Sampel Uji Resmi — Label Asli: **{chosen_letter}** (28×28)"
            else:
                uploaded = st.file_uploader(
                    "Unggah gambar tangan statis (.png, .jpg, .jpeg):",
                    type=["png", "jpg", "jpeg"],
                )
                center_crop = st.checkbox("Potong persegi di tengah (center crop) sebelum resize 28×28", value=True)
                if uploaded is not None:
                    try:
                        input_img, orig_size = preprocess_uploaded_image(uploaded, center_crop=center_crop)
                        input_caption = f"Gambar Unggahan ({orig_size[0]}×{orig_size[1]} → 28×28 grayscale)"
                        if orig_size != IMAGE_SHAPE:
                            st.warning(
                                f"Citra asli berukuran {orig_size[0]}×{orig_size[1]} piksel dan otomatis dikonversi ke "
                                "28×28 *grayscale*. Untuk hasil terbaik, gunakan citra tangan terpotong dengan latar polos."
                            )
                    except ValueError as err:
                        st.error(str(err))
                else:
                    st.info("Unggah file PNG/JPG atau beralih ke mode **Sampel Data Uji Resmi** untuk mencoba cepat.")

        with ctrl_col2:
            st.subheader("2. Simulasi Gangguan Kualitas Citra")
            cond_key = st.radio(
                "Preset kondisi uji (sesuai protokol paper):",
                options=list(CONDITIONS),
                format_func=lambda k: CONDITION_LABELS[k],
                horizontal=True,
            )

            use_custom = st.toggle("Sesuaikan intensitas gangguan secara manual", value=False)
            blur_sigma = 1.0
            bright_factor = 0.65 if cond_key == "redup" else 1.25
            noise_sigma = 0.06

            if use_custom:
                if cond_key == "blur":
                    blur_sigma = st.slider("Gaussian Blur (σ piksel)", 0.2, 2.5, 1.0, 0.1)
                elif cond_key == "redup":
                    bright_factor = st.slider("Faktor Pengali Redup", 0.20, 0.95, 0.65, 0.05)
                elif cond_key == "terang":
                    bright_factor = st.slider("Faktor Pengali Terang", 1.05, 2.00, 1.25, 0.05)
                elif cond_key == "noise":
                    noise_sigma = st.slider("Simpangan Baku Gaussian Noise (σ)", 0.01, 0.20, 0.06, 0.01)
                else:
                    st.caption("Mode Normal tidak menerapkan gangguan pada citra.")

        if input_img is not None:
            st.divider()
            degraded = apply_degradation(
                input_img,
                cond_key,
                blur_sigma=blur_sigma,
                brightness_factor=bright_factor,
                noise_sigma=noise_sigma,
            )

            res_df, top3_details, hog_vis, lbp_vis = run_multi_model_inference(
                degraded, models, selected_sids, letter_map, true_label=true_label
            )

            vis_col1, vis_col2, vis_col3 = st.columns([1.0, 1.1, 1.5], gap="medium")

            with vis_col1:
                st.markdown("#### 🖼️ Citra Masukan")
                fig_img, axes = plt.subplots(1, 2, figsize=(4.6, 2.4))
                axes[0].imshow(input_img, cmap="gray", vmin=0, vmax=255)
                axes[0].set_title("Asli (Normal)", fontsize=9)
                axes[0].axis("off")

                axes[1].imshow(degraded, cmap="gray", vmin=0, vmax=255)
                axes[1].set_title(f"Uji: {cond_key.capitalize()}", fontsize=9)
                axes[1].axis("off")
                fig_img.tight_layout()
                st.pyplot(fig_img, use_container_width=True)
                plt.close(fig_img)
                st.caption(input_caption)

            with vis_col2:
                st.markdown("#### 🔍 Ekstraksi Fitur (HOG & LBP)")
                fig_feat, axes_f = plt.subplots(1, 2, figsize=(4.6, 2.4))
                axes_f[0].imshow(hog_vis, cmap="inferno")
                axes_f[0].set_title("Peta Gradien HOG", fontsize=9)
                axes_f[0].axis("off")

                axes_f[1].imshow(lbp_vis, cmap="viridis")
                axes_f[1].set_title("Peta Tekstur LBP", fontsize=9)
                axes_f[1].axis("off")
                fig_feat.tight_layout()
                st.pyplot(fig_feat, use_container_width=True)
                plt.close(fig_feat)
                st.caption(
                    "Perhatikan bagaimana *blur* melemahkan tepi HOG, sedangkan *noise* mengacak pola biner LBP."
                )

            with vis_col3:
                st.markdown("#### 🎯 Komparasi Prediksi S1–S4")
                if "S3" in top3_details:
                    s3_row = res_df[res_df["Skenario"] == MODEL_SPECS["S3"]["name"]].iloc[0]
                    k1, k2, k3 = st.columns(3)
                    k1.metric(
                        "Prediksi Model Terbaik (S3)",
                        s3_row["Prediksi"],
                        delta=s3_row["Status"] if true_label is not None else None,
                    )
                    k2.metric("Skor Margin Top-1", f"{s3_row['Margin Top-1']:.3f}")
                    k3.metric("Total Waktu CPU", f"{s3_row['Total (ms)']:.2f} ms")

                st.dataframe(res_df, use_container_width=True, hide_index=True)

            focus_sid = "S3" if "S3" in top3_details else selected_sids[0]
            st.markdown(f"#### 📈 Top-3 Kandidat Huruf — {MODEL_SPECS[focus_sid]['name']} (Skor *Decision Margin*)")
            top3_df = pd.DataFrame(top3_details[focus_sid])
            fig_bar = px.bar(
                top3_df,
                x="Skor Margin",
                y="Huruf",
                orientation="h",
                text="Skor Margin",
                color="Skor Margin",
                color_continuous_scale="Teal",
            )
            fig_bar.update_traces(texttemplate="%{text:.3f}", textposition="outside")
            fig_bar.update_layout(
                yaxis={"categoryorder": "total ascending"},
                height=230,
                margin=dict(l=10, r=30, t=10, b=10),
                coloraxis_showscale=False,
            )
            st.plotly_chart(fig_bar, use_container_width=True)
            st.caption(
                "*Catatan:* `LinearSVC` menghasilkan skor jarak margin (`decision_function`), bukan probabilitas terkalibrasi. "
                "Semakin lebar jarak antara peringkat 1 dan 2, semakin tegas pemisahan hyperplane antarkelas."
            )

# =============================================================================
# TAB 2: DASHBOARD EVALUASI & KETAHANAN
# =============================================================================
with tab2:
    st.subheader("Ringkasan Hasil Eksperimen Penuh (27.455 Train | 7.172 Test | 24 Kelas)")
    st.caption(f"Sumber data evaluasi: {eval_source}")

    s3_norm = eval_df[(eval_df["skenario"] == "S3") & (eval_df["kondisi"] == "normal")]
    s3_acc = float(s3_norm["akurasi"].iloc[0]) * 100 if not s3_norm.empty else 90.17
    s3_f1 = float(s3_norm["macro_f1"].iloc[0]) * 100 if not s3_norm.empty else 89.73
    s3_size = model_sizes_kb.get("S3", 294.7)
    s4_size = model_sizes_kb.get("S4", 2410.1)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Model Terbaik", "S3 (HOG + LBP)", "C = 0.1")
    m2.metric("Akurasi Normal (S3)", f"{s3_acc:.2f}%", f"Macro F1: {s3_f1:.2f}%")
    m3.metric("Ukuran Berkas S3", f"{s3_size:.1f} KB", f"vs S4 PCA: {s4_size:.1f} KB")
    m4.metric("Evaluasi Penuh 5 Kondisi", "36,4 detik", "7.172 citra × 4 model")

    st.divider()

    chart_col1, chart_col2 = st.columns(2, gap="large")

    plot_df = eval_df.copy()
    plot_df["Macro F1 (%)"] = plot_df["macro_f1"] * 100.0
    plot_df["Akurasi (%)"] = plot_df["akurasi"] * 100.0
    plot_df["Label Skenario"] = plot_df["skenario"].map(lambda s: MODEL_SPECS[s]["name"])
    plot_df["kondisi"] = pd.Categorical(plot_df["kondisi"], categories=list(CONDITIONS), ordered=True)
    plot_df = plot_df.sort_values(["skenario", "kondisi"])

    with chart_col1:
        st.markdown("#### 📉 Ketahanan Macro F1 pada 5 Kondisi Gambar")
        fig_line = px.line(
            plot_df,
            x="kondisi",
            y="Macro F1 (%)",
            color="Label Skenario",
            markers=True,
            hover_data={"Akurasi (%)": ":.2f", "Macro F1 (%)": ":.2f"},
        )
        fig_line.update_layout(
            xaxis_title="Kondisi Kualitas Gambar Uji",
            yaxis_title="Macro F1 (%)",
            yaxis_range=[0, 100],
            legend_title="Skenario",
            height=380,
        )
        st.plotly_chart(fig_line, use_container_width=True)

    with chart_col2:
        st.markdown("#### ⚖️ Trade-off: Ukuran Model (KB) vs Macro F1 Normal")
        norm_only = plot_df[plot_df["kondisi"] == "normal"].copy()
        norm_only["Ukuran Model (KB)"] = norm_only["skenario"].map(lambda s: round(model_sizes_kb.get(s, 0.0), 1))
        norm_only["Dimensi Fitur"] = norm_only["skenario"].map(lambda s: MODEL_SPECS[s]["dims"])

        fig_scatter = px.scatter(
            norm_only,
            x="Ukuran Model (KB)",
            y="Macro F1 (%)",
            color="Label Skenario",
            size="Dimensi Fitur",
            text="skenario",
            log_x=True,
            hover_data=["Akurasi (%)", "Dimensi Fitur", "Ukuran Model (KB)"],
        )
        fig_scatter.update_traces(textposition="top center")
        fig_scatter.update_layout(
            xaxis_title="Ukuran Model (KB, skala log)",
            yaxis_title="Macro F1 Normal (%)",
            yaxis_range=[55, 96],
            height=380,
            showlegend=False,
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
        st.caption(
            "Penerapan PCA pada **S4** memangkas dimensi fitur 70,3% (1.456 → 433), namun memperbesar ukuran file "
            "sekitar **8× lipat** (~2,41 MB) karena matriks proyeksi PCA (1.456 × 433) ikut tersimpan."
        )

    st.markdown("#### 📋 Tabel Penurunan Macro F1 terhadap Kondisi Normal (ΔF1 dalam Poin Persentase)")
    pivot_f1 = plot_df.pivot(index="Label Skenario", columns="kondisi", values="Macro F1 (%)")[list(CONDITIONS)]
    delta_df = pd.DataFrame(index=pivot_f1.index)
    delta_df["Normal (%)"] = pivot_f1["normal"].round(2)
    for c in ("blur", "redup", "terang", "noise"):
        delta_df[f"Δ {c.capitalize()} (poin)"] = (pivot_f1["normal"] - pivot_f1[c]).round(2)
    st.dataframe(delta_df, use_container_width=True)

    st.divider()

    st.markdown("#### 🔎 Confusion Matrix & Evaluasi Per Kelas (Kondisi Normal)")
    cm_sid = st.selectbox(
        "Pilih skenario untuk inspeksi Confusion Matrix & F1 per huruf:",
        options=["S3", "S1", "S4", "S2"],
        format_func=lambda s: MODEL_SPECS[s]["name"],
    )

    err_col1, err_col2 = st.columns([1.25, 1.0], gap="large")
    with err_col1:
        cm_img = find_file(f"confusion_matrix_{cm_sid}_normal.png", [RESULTS_DIR, BASE_DIR])
        if cm_img is not None:
            st.image(str(cm_img), caption=f"Confusion Matrix {MODEL_SPECS[cm_sid]['name']} (Normal)", use_container_width=True)
        else:
            st.info(f"Gambar `results/confusion_matrix_{cm_sid}_normal.png` belum tersedia di repositori.")

    with err_col2:
        rep_df = load_classification_report(cm_sid)
        if rep_df is not None:
            letter_rows = rep_df.loc[[idx for idx in rep_df.index if len(str(idx)) == 1]].copy()
            letter_rows = letter_rows.sort_values("f1-score", ascending=True)
            lowest3 = ", ".join(
                f"**{idx}** ({row['f1-score']:.2f})" for idx, row in letter_rows.head(3).iterrows()
            )
            st.markdown(f"**3 Huruf dengan F1 Terendah ({cm_sid}):** {lowest3}")
            st.dataframe(
                letter_rows[["precision", "recall", "f1-score", "support"]].style.format(
                    {"precision": "{:.3f}", "recall": "{:.3f}", "f1-score": "{:.3f}", "support": "{:.0f}"}
                ),
                use_container_width=True,
                height=380,
            )
            st.caption(
                "Huruf **M, N, dan E** sama-sama membentuk kepalan jari terlipat sehingga sangat mirip pada resolusi 28×28, "
                "sedangkan **V dan W** hanya dibedakan oleh satu jari tambahan."
            )
        else:
            st.info(f"File `results/classification_report_{cm_sid}_normal.csv` tidak ditemukan.")

# =============================================================================
# TAB 3: METODOLOGI & REPRODUKSIBILITAS
# =============================================================================
with tab3:
    st.subheader("Metodologi Penelitian & Artefak Reproduksibilitas")

    m_col1, m_col2 = st.columns([1.3, 1.0], gap="large")
    with m_col1:
        st.markdown(
            """
            #### Alur Eksperimen Terkontrol
            1. **Dataset:** *Sign Language MNIST* (27.455 citra latih, 7.172 citra uji, 24 kelas huruf statis A–Y tanpa J & Z, ukuran 28×28 *grayscale*).
            2. **Pencegahan *Data Leakage*:** Validasi terstratifikasi 20% (`random_state=42`) diambil murni dari data latih. `StandardScaler` dan `PCA` hanya di-*fit* pada data latih.
            3. **Empat Konfigurasi Fitur (Pengklasifikasi Identik `LinearSVC`):**
               - **S1 (`HOG`):** 9 orientasi, sel 4×4, blok 2×2, normalisasi `L2-Hys` → **1.296 fitur** ($C=10$).
               - **S2 (`LBP`):** Pola *uniform* ($P=8, R=1$) pada *grid* 4×4 blok 7×7 → **160 fitur** ($C=1$).
               - **S3 (`HOG + LBP`):** Konkatenasi fitur bentuk dan tekstur → **1.456 fitur** ($C=0,1$).
               - **S4 (`HOG + LBP + PCA`):** Reduksi dimensi mempertahankan 95% variansi → **433 komponen** ($C=0,1$).
            4. **Evaluasi Ketahanan:** Seluruh model dilatih pada citra bersih, lalu diuji pada 5 kondisi: **Normal**, **Gaussian Blur** ($\\sigma=1,0$), **Redup** ($\\times 0,65$), **Terang** ($\\times 1,25$ + *clipping*), dan **Gaussian Noise** ($\\sigma=0,06$).
            """
        )

    with m_col2:
        st.markdown("#### 🔬 Reproduksibilitas Code Ocean")
        st.success(
            f"**Compute Capsule Terverifikasi / Disubmit:**\n\n"
            f"- **Capsule ID:** `7997775`\n"
            f"- **Provisional DOI:** `{CODE_OCEAN_DOI}`\n"
            f"- **Status Run:** Reproducible Run selesai dalam ~36 detik (CPU)"
        )
        st.link_button("🔗 Buka Kapsul Code Ocean (DOI)", CODE_OCEAN_URL, use_container_width=True)

        st.markdown("#### ⚠️ Batasan Domain & Transparansi")
        st.warning(
            "- Model dilatih pada citra tangan yang sudah di-*crop* rapi (28×28) dengan latar homogen, "
            "bukan tangkapan *webcam* bebas berlatar kompleks.\n"
            "- Kerapuhan ekstrem pada *Gaussian noise* (>53 poin penurunan F1) menunjukkan perlunya "
            "filter *denoising* atau *noise-augmented training* sebelum implementasi lapangan.\n"
            "- Tidak mencakup SIBI, BISINDO, maupun huruf dinamis **J** dan **Z**."
        )

    st.divider()
    spec_rows = [
        {
            "Skenario": spec["name"],
            "Dimensi Fitur": spec["dims"],
            "C Terpilih": spec["c_val"],
            "Ukuran Model (KB)": round(model_sizes_kb.get(sid, 0.0), 1),
            "Deskripsi": spec["desc"],
        }
        for sid, spec in MODEL_SPECS.items()
    ]
    st.markdown("#### 📦 Ringkasan Artefak Model Terpasang")
    st.dataframe(pd.DataFrame(spec_rows), use_container_width=True, hide_index=True)