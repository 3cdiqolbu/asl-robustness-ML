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
# 1. KONFIGURASI HALAMAN, PALET, & KONSTANTA
# =============================================================================
st.set_page_config(
    page_title="ASL Static Robustness Lab",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded",
)

SEED = 42
IMAGE_SHAPE = (28, 28)
LABELS = np.array([i for i in range(26) if i not in (9, 25)], dtype=np.int32)
CONDITIONS = ("normal", "blur", "redup", "terang", "noise")
CONDITION_SHORT = {
    "normal": "Normal",
    "blur": "Blur",
    "redup": "Redup",
    "terang": "Terang",
    "noise": "Noise",
}
CONDITION_LABELS = {
    "normal": "Normal (Citra asli)",
    "blur": "Gaussian Blur (σ = 1.0)",
    "redup": "Redup (×0.65)",
    "terang": "Terang (×1.25)",
    "noise": "Gaussian Noise (σ = 0.06)",
}

# Selaras dengan grafik jurnal/Code Ocean: S1 biru, S2 oranye, S3 teal, S4 merah
SCENARIO_COLORS = {
    "S1 (HOG)": "#2563EB",
    "S2 (LBP)": "#EA580C",
    "S3 (HOG+LBP)": "#0F766E",
    "S4 (HOG+LBP+PCA)": "#DC2626",
}

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
RESULTS_DIR = BASE_DIR / "results"
GITHUB_URL = "https://github.com/3cdiqolbu/asl-robustness-ML"
CODE_OCEAN_DOI = "10.24433/CO.7997775.v1"
CODE_OCEAN_URL = "https://doi.org/10.24433/CO.7997775.v1"

MODEL_SPECS = {
    "S1": {
        "name": "S1 (HOG)",
        "short": "S1 · HOG",
        "feature": "HOG",
        "file": "model_S1_hog_svm.joblib",
        "dims": 1296,
        "c_val": 10.0,
        "desc": "Kontur & arah gradien (1.296 fitur)",
    },
    "S2": {
        "name": "S2 (LBP)",
        "short": "S2 · LBP",
        "feature": "LBP",
        "file": "model_S2_lbp_svm.joblib",
        "dims": 160,
        "c_val": 1.0,
        "desc": "Tekstur lokal uniform grid 4×4 (160 fitur)",
    },
    "S3": {
        "name": "S3 (HOG+LBP)",
        "short": "S3 · HOG+LBP",
        "feature": "HOG+LBP",
        "file": "model_S3_hog_lbp_svm.joblib",
        "dims": 1456,
        "c_val": 0.1,
        "desc": "Fusi bentuk + tekstur — Model Terbaik (1.456 fitur)",
    },
    "S4": {
        "name": "S4 (HOG+LBP+PCA)",
        "short": "S4 · +PCA",
        "feature": "HOG+LBP+PCA",
        "file": "model_S4_hog_lbp_pca_svm.joblib",
        "dims": 433,
        "c_val": 0.1,
        "desc": "Fusi + PCA 95% variansi (433 komponen)",
    },
}

# Fallback dari hasil evaluation_metrics.txt (verifikasi Code Ocean)
FALLBACK_METRICS = pd.DataFrame(
    [
        {"skenario": "S1", "fitur": "HOG", "kondisi": "normal", "akurasi": 0.8851, "macro_f1": 0.8818, "macro_precision": 0.8822, "macro_recall": 0.8895, "macro_auc_ovr": 0.9881},
        {"skenario": "S1", "fitur": "HOG", "kondisi": "blur", "akurasi": 0.7967, "macro_f1": 0.7860, "macro_precision": np.nan, "macro_recall": np.nan, "macro_auc_ovr": np.nan},
        {"skenario": "S1", "fitur": "HOG", "kondisi": "redup", "akurasi": 0.8773, "macro_f1": 0.8682, "macro_precision": np.nan, "macro_recall": np.nan, "macro_auc_ovr": np.nan},
        {"skenario": "S1", "fitur": "HOG", "kondisi": "terang", "akurasi": 0.8239, "macro_f1": 0.8180, "macro_precision": np.nan, "macro_recall": np.nan, "macro_auc_ovr": np.nan},
        {"skenario": "S1", "fitur": "HOG", "kondisi": "noise", "akurasi": 0.3701, "macro_f1": 0.3515, "macro_precision": np.nan, "macro_recall": np.nan, "macro_auc_ovr": np.nan},
        {"skenario": "S2", "fitur": "LBP", "kondisi": "normal", "akurasi": 0.6698, "macro_f1": 0.6521, "macro_precision": 0.6551, "macro_recall": 0.6600, "macro_auc_ovr": 0.9562},
        {"skenario": "S2", "fitur": "LBP", "kondisi": "blur", "akurasi": 0.3035, "macro_f1": 0.2925, "macro_precision": np.nan, "macro_recall": np.nan, "macro_auc_ovr": np.nan},
        {"skenario": "S2", "fitur": "LBP", "kondisi": "redup", "akurasi": 0.6319, "macro_f1": 0.6178, "macro_precision": np.nan, "macro_recall": np.nan, "macro_auc_ovr": np.nan},
        {"skenario": "S2", "fitur": "LBP", "kondisi": "terang", "akurasi": 0.5305, "macro_f1": 0.5152, "macro_precision": np.nan, "macro_recall": np.nan, "macro_auc_ovr": np.nan},
        {"skenario": "S2", "fitur": "LBP", "kondisi": "noise", "akurasi": 0.0474, "macro_f1": 0.0212, "macro_precision": np.nan, "macro_recall": np.nan, "macro_auc_ovr": np.nan},
        {"skenario": "S3", "fitur": "HOG+LBP", "kondisi": "normal", "akurasi": 0.9017, "macro_f1": 0.8973, "macro_precision": 0.8979, "macro_recall": 0.9052, "macro_auc_ovr": 0.9923},
        {"skenario": "S3", "fitur": "HOG+LBP", "kondisi": "blur", "akurasi": 0.8253, "macro_f1": 0.8192, "macro_precision": np.nan, "macro_recall": np.nan, "macro_auc_ovr": np.nan},
        {"skenario": "S3", "fitur": "HOG+LBP", "kondisi": "redup", "akurasi": 0.8956, "macro_f1": 0.8899, "macro_precision": np.nan, "macro_recall": np.nan, "macro_auc_ovr": np.nan},
        {"skenario": "S3", "fitur": "HOG+LBP", "kondisi": "terang", "akurasi": 0.8463, "macro_f1": 0.8394, "macro_precision": np.nan, "macro_recall": np.nan, "macro_auc_ovr": np.nan},
        {"skenario": "S3", "fitur": "HOG+LBP", "kondisi": "noise", "akurasi": 0.3404, "macro_f1": 0.3255, "macro_precision": np.nan, "macro_recall": np.nan, "macro_auc_ovr": np.nan},
        {"skenario": "S4", "fitur": "HOG+LBP+PCA", "kondisi": "normal", "akurasi": 0.8865, "macro_f1": 0.8795, "macro_precision": 0.8827, "macro_recall": 0.8840, "macro_auc_ovr": 0.9876},
        {"skenario": "S4", "fitur": "HOG+LBP+PCA", "kondisi": "blur", "akurasi": 0.7773, "macro_f1": 0.7678, "macro_precision": np.nan, "macro_recall": np.nan, "macro_auc_ovr": np.nan},
        {"skenario": "S4", "fitur": "HOG+LBP+PCA", "kondisi": "redup", "akurasi": 0.8852, "macro_f1": 0.8774, "macro_precision": np.nan, "macro_recall": np.nan, "macro_auc_ovr": np.nan},
        {"skenario": "S4", "fitur": "HOG+LBP+PCA", "kondisi": "terang", "akurasi": 0.8348, "macro_f1": 0.8275, "macro_precision": np.nan, "macro_recall": np.nan, "macro_auc_ovr": np.nan},
        {"skenario": "S4", "fitur": "HOG+LBP+PCA", "kondisi": "noise", "akurasi": 0.3583, "macro_f1": 0.3365, "macro_precision": np.nan, "macro_recall": np.nan, "macro_auc_ovr": np.nan},
    ]
)


# =============================================================================
# 2. CUSTOM CSS RINGAN (POLISH SPACING, KARTU, & TIPOGRAFI)
# =============================================================================
def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 3.5rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        .hero-card {
            background: linear-gradient(135deg, #0F172A 0%, #134E4A 100%);
            color: #F8FAFC;
            padding: 1.35rem 1.65rem;
            border-radius: 14px;
            margin-bottom: 1.1rem;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.08);
        }
        .hero-title {
            font-size: 1.55rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin: 0 0 0.25rem 0;
            color: #FFFFFF;
            line-height: 1.25;
        }
        .hero-sub {
            font-size: 0.92rem;
            color: #CCFBF1;
            margin: 0 0 0.8rem 0;
            line-height: 1.45;
        }
        .hero-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
        }
        .hero-pill {
            font-size: 0.75rem;
            font-weight: 500;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.13);
            color: #F0FDFA;
            border: 1px solid rgba(255, 255, 255, 0.18);
        }
        .pred-card {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            padding: 0.9rem 1.1rem;
            border-radius: 12px;
            background: #F0FDFA;
            border: 1px solid #99F6E4;
            margin-bottom: 0.8rem;
        }
        .pred-left {
            display: flex;
            align-items: center;
            gap: 0.9rem;
        }
        .pred-letter {
            width: 58px;
            height: 58px;
            border-radius: 12px;
            background: #0F766E;
            color: #FFFFFF;
            font-size: 1.95rem;
            font-weight: 800;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .pred-meta-label {
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #475569;
            font-weight: 600;
        }
        .pred-meta-val {
            font-size: 1.02rem;
            font-weight: 700;
            color: #0F172A;
            margin-top: 0.05rem;
        }
        .status-ok {
            display: inline-block;
            padding: 0.24rem 0.7rem;
            border-radius: 999px;
            background: #DCFCE7;
            color: #166534;
            font-size: 0.78rem;
            font-weight: 700;
            border: 1px solid #BBF7D0;
        }
        .status-err {
            display: inline-block;
            padding: 0.24rem 0.7rem;
            border-radius: 999px;
            background: #FEE2E2;
            color: #991B1B;
            font-size: 0.78rem;
            font-weight: 700;
            border: 1px solid #FECACA;
        }
        .status-neutral {
            display: inline-block;
            padding: 0.24rem 0.7rem;
            border-radius: 999px;
            background: #E2E8F0;
            color: #334155;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
            border-bottom: 1px solid #E2E8F0;
            padding-bottom: 0.15rem;
        }
        .stTabs [data-baseweb="tab"] {
            font-weight: 600;
            font-size: 0.92rem;
            padding: 0.55rem 0.95rem;
            border-radius: 8px 8px 0 0;
        }
        .step-num {
            display: inline-block;
            width: 26px;
            height: 26px;
            line-height: 26px;
            text-align: center;
            border-radius: 999px;
            background: #0F766E;
            color: #FFFFFF;
            font-weight: 700;
            font-size: 0.8rem;
            margin-bottom: 0.4rem;
        }
        .step-title {
            font-size: 0.95rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.25rem;
        }
        .step-body {
            font-size: 0.84rem;
            color: #475569;
            line-height: 1.45;
            margin: 0;
            min-height: 5.6rem;
        }
        .side-kv {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.75rem 0.9rem;
            font-size: 0.82rem;
            color: #334155;
            line-height: 1.55;
        }
        .side-kv b {
            color: #0F172A;
        }
        .section-title {
            font-size: 1.02rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0 0 0.2rem 0;
        }
        .section-sub {
            font-size: 0.82rem;
            color: #64748B;
            margin: 0 0 0.75rem 0;
        }
        .empty-state {
            text-align: center;
            padding: 2.4rem 1.2rem;
            border: 1.5px dashed #CBD5E1;
            border-radius: 12px;
            background: #FFFFFF;
            color: #475569;
        }
        .empty-state b {
            display: block;
            font-size: 1rem;
            color: #0F172A;
            margin-bottom: 0.25rem;
        }
        footer { visibility: hidden; }
        @media (max-width: 640px) {
            .block-container { padding-left: 1rem; padding-right: 1rem; }
            .hero-card { padding: 1.05rem 1.1rem; }
            .hero-title { font-size: 1.3rem; }
            .step-body { min-height: 0; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# 3. UTILITAS PEMUATAN ARTEFAK (CACHE)
# =============================================================================
def style_fig(fig):
    fig.update_layout(
        font=dict(size=12, color="#334155"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(bgcolor="#FFFFFF", font_size=12, bordercolor="#CBD5E1"),
    )
    fig.update_xaxes(gridcolor="#E2E8F0", linecolor="#CBD5E1", zeroline=False)
    fig.update_yaxes(gridcolor="#E2E8F0", linecolor="#CBD5E1", zeroline=False)
    return fig


def status_style(val: str) -> str:
    text = str(val)
    if text.startswith("✓"):
        return "color: #166534; font-weight: 600;"
    if text.startswith("✗"):
        return "color: #991B1B; font-weight: 600;"
    return "color: #64748B;"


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
    for fname, label in [
        ("evaluation_metrics.csv", "CSV Resmi (evaluation_metrics.csv)"),
        ("PERBANDINGAN_S1_S2_S3_S4.csv", "CSV Perbandingan (PERBANDINGAN_S1_S2_S3_S4.csv)"),
    ]:
        path = find_file(fname, [RESULTS_DIR, BASE_DIR])
        if path is not None:
            return pd.read_csv(path), label
    return FALLBACK_METRICS.copy(), "Ringkasan Verifikasi Code Ocean"


@st.cache_data
def load_classification_report(scenario: str) -> pd.DataFrame | None:
    path = find_file(f"classification_report_{scenario}_normal.csv", [RESULTS_DIR, BASE_DIR])
    if path is None:
        return None
    return pd.read_csv(path, index_col=0)


# =============================================================================
# 4. PRAPROSES, DEGRADASI, & INFERENSI (IDENTIK DENGAN test.py)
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

        is_correct = (pred_cls == true_label) if true_label is not None else None
        status = "—" if is_correct is None else ("✓ Benar" if is_correct else "✗ Salah")

        rows.append(
            {
                "Skenario": MODEL_SPECS[sid]["name"],
                "Prediksi": pred_letter,
                "Status": status,
                "Margin Top-1": round(top1_score, 3),
                "Gap 1–2": round(margin_gap, 3),
                "Waktu CPU (ms)": round(t_ext_ms + t_pred_ms, 2),
                "sid": sid,
                "ext_ms": round(t_ext_ms, 2),
                "pred_ms": round(t_pred_ms, 2),
                "is_correct": is_correct,
            }
        )

        top3_details[sid] = [
            {"Huruf": letter_map[int(classes[idx])], "Skor Margin": float(scores[idx])}
            for idx in order[:3]
        ]

    return pd.DataFrame(rows), top3_details, hog_vis, lbp_vis


def build_visual_grid(
    orig: np.ndarray,
    degraded: np.ndarray,
    hog_vis: np.ndarray,
    lbp_vis: np.ndarray,
    cond_key: str,
) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(5.2, 5.0), facecolor="#FFFFFF")
    panels = [
        (axes[0, 0], orig, "gray", "1. Citra Asli (28×28)", (0, 255)),
        (axes[0, 1], degraded, "gray", f"2. Kondisi: {CONDITION_SHORT[cond_key]}", (0, 255)),
        (axes[1, 0], hog_vis, "inferno", "3. Peta Gradien HOG", None),
        (axes[1, 1], lbp_vis, "viridis", "4. Peta Tekstur LBP", None),
    ]
    for ax, img, cmap, title, vlim in panels:
        kwargs = {"cmap": cmap, "interpolation": "nearest"}
        if vlim is not None:
            kwargs["vmin"], kwargs["vmax"] = vlim
        ax.imshow(img, **kwargs)
        ax.set_title(title, fontsize=9.5, fontweight="bold", color="#0F172A", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#CBD5E1")
            spine.set_linewidth(0.9)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.92, bottom=0.03, wspace=0.10, hspace=0.18)
    return fig


# =============================================================================
# 5. INISIALISASI & SIDEBAR BERSIH
# =============================================================================
inject_custom_css()
letter_map = load_letter_map()
models, model_sizes_kb = load_models()
sample_df = load_sample_dataset()
eval_df, eval_source = load_eval_metrics()

with st.sidebar:
    st.markdown("### 🤟 ASL Robustness Lab")
    st.caption("Klasifikasi 24 alfabet ASL statis berbasis CPU (HOG, LBP, PCA + Linear SVM).")

    st.divider()
    st.markdown("**Model Aktif pada Tab 1**")
    available_sids = list(models.keys())
    selected_sids = st.pills(
        "Pilih skenario yang dibandingkan",
        options=available_sids,
        selection_mode="multi",
        default=available_sids,
        format_func=lambda s: MODEL_SPECS[s]["short"],
        label_visibility="collapsed",
    )
    selected_sids = selected_sids or []

    st.divider()
    st.markdown("**Ringkasan Sistem**")
    st.markdown(
        """
        <div class="side-kv">
            <b>Dataset:</b> Sign Language MNIST (28×28)<br>
            <b>Kelas:</b> 24 huruf A–Y <i>(tanpa J &amp; Z)</i><br>
            <b>Model Utama:</b> S3 (HOG + LBP + LinearSVC)<br>
            <b>Cakupan:</b> Citra statis terpotong (CPU-only)
        </div>
        """,
        unsafe_allow_html=True,
    )

    asl_ref_img = find_file("american_sign_language.png", [BASE_DIR, ARTIFACTS_DIR])
    if asl_ref_img is not None:
        st.write("")
        with st.expander("Panduan Visual Alfabet ASL"):
            st.image(str(asl_ref_img), caption="Referensi 24 gestur huruf statis ASL", width="stretch")

    st.divider()
    st.caption(
        "**Informatika UMM**\n\n"
        "Tricahyo Diqolbu · M. Rayhan Shaffarukhan Alkamaly · Reva Trisdianto\n\n"
        "Pembimbing: **Agus Eko Minarno**"
    )

# =============================================================================
# 6. HERO HEADER & NAVIGASI TAB
# =============================================================================
st.markdown(
    """
    <div class="hero-card">
        <p class="hero-title">ASL Static Robustness Lab</p>
        <p class="hero-sub">
            Perbandingan interaktif fitur <b>HOG</b>, <b>LBP</b>, fusi <b>HOG+LBP</b>, dan <b>PCA</b> pada Linear SVM
            terhadap variasi kualitas gambar (normal, blur, redup, terang, dan noise).
        </p>
        <div class="hero-pills">
            <span class="hero-pill">Sign Language MNIST</span>
            <span class="hero-pill">24 Kelas Statis (A–Y)</span>
            <span class="hero-pill">Model Utama: S3 (90,17% Akurasi)</span>
            <span class="hero-pill">Code Ocean DOI: 10.24433/CO.7997775.v1</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not models:
    st.error(
        "Berkas model `.joblib` tidak ditemukan di folder `artifacts/`. "
        "Pastikan keempat file `model_S1..S4*.joblib` berada di dalam `artifacts/`."
    )
    st.stop()

tab1, tab2, tab3 = st.tabs(
    [
        ":material/science: Lab Uji & Simulasi Gangguan",
        ":material/analytics: Evaluasi & Ketahanan (S1–S4)",
        ":material/menu_book: Metodologi & Reproduksibilitas",
    ]
)

# =============================================================================
# TAB 1: INTERACTIVE ROBUSTNESS LAB
# =============================================================================
with tab1:
    if not selected_sids:
        st.warning("Aktifkan minimal satu model (S1–S4) pada Sidebar untuk melihat hasil prediksi.")
    else:
        with st.container(border=True):
            c_in, c_cond = st.columns([1.15, 1.35], gap="large")

            input_img = None
            true_label = None
            input_caption = ""

            with c_in:
                st.markdown('<p class="section-title">1. Sumber Citra</p>', unsafe_allow_html=True)
                input_mode = st.segmented_control(
                    "Pilih sumber gambar",
                    options=["Sampel Uji Resmi", "Unggah Gambar"],
                    default="Sampel Uji Resmi",
                    label_visibility="collapsed",
                )
                if input_mode is None:
                    input_mode = "Sampel Uji Resmi"

                if input_mode == "Sampel Uji Resmi":
                    if sample_df is None:
                        st.error("File `artifacts/sample_asl.csv` tidak ditemukan.")
                    else:
                        available_letters = [letter_map[int(lbl)] for lbl in sample_df["label"].tolist()]
                        if "selected_letter" not in st.session_state:
                            st.session_state["selected_letter"] = "M"

                        sel_col, preset_col = st.columns([1.0, 1.65], gap="small")
                        with sel_col:
                            default_idx = (
                                available_letters.index(st.session_state["selected_letter"])
                                if st.session_state["selected_letter"] in available_letters
                                else 0
                            )
                            chosen_letter = st.selectbox(
                                "Huruf:",
                                options=available_letters,
                                index=default_idx,
                                label_visibility="collapsed",
                            )
                            st.session_state["selected_letter"] = chosen_letter

                        with preset_col:
                            p_cols = st.columns(4)
                            for col_btn, (lbl_btn, target_l) in zip(
                                p_cols, [("A", "A"), ("M*", "M"), ("N*", "N"), ("V*", "V")]
                            ):
                                if col_btn.button(lbl_btn, width="stretch", help=f"Uji cepat huruf {target_l}"):
                                    st.session_state["selected_letter"] = target_l
                                    st.rerun()

                        st.caption("Tombol cepat bertanda `*` adalah huruf rawan tertukar di resolusi 28×28.")
                        row_idx = available_letters.index(st.session_state["selected_letter"])
                        row_data = sample_df.iloc[row_idx]
                        true_label = int(row_data["label"])
                        input_img = row_data.drop(labels=["label"]).to_numpy(dtype=np.uint8).reshape(IMAGE_SHAPE)
                        input_caption = f"Sampel uji resmi · Label asli: {st.session_state['selected_letter']}"
                else:
                    uploaded = st.file_uploader(
                        "Unggah PNG/JPG tangan statis:",
                        type=["png", "jpg", "jpeg"],
                        label_visibility="collapsed",
                    )
                    center_crop = st.checkbox("Auto center-crop persegi sebelum resize 28×28", value=True)
                    if uploaded is not None:
                        try:
                            input_img, orig_size = preprocess_uploaded_image(uploaded, center_crop=center_crop)
                            input_caption = f"Citra unggahan ({orig_size[0]}×{orig_size[1]} → 28×28 grayscale)"
                            if orig_size != IMAGE_SHAPE:
                                st.caption(
                                    f"Dikonversi otomatis dari {orig_size[0]}×{orig_size[1]} ke 28×28 *grayscale*."
                                )
                        except ValueError as err:
                            st.error(str(err))
                    else:
                        st.caption("Unggah file PNG/JPG tangan berlatar polos, atau gunakan **Sampel Uji Resmi**.")

            with c_cond:
                st.markdown('<p class="section-title">2. Kondisi Kualitas Citra</p>', unsafe_allow_html=True)
                cond_key = st.segmented_control(
                    "Pilih kondisi uji",
                    options=list(CONDITIONS),
                    default="normal",
                    format_func=lambda k: CONDITION_SHORT[k],
                    label_visibility="collapsed",
                )
                if cond_key is None:
                    cond_key = "normal"

                blur_sigma = 1.0
                bright_factor = 0.65 if cond_key == "redup" else 1.25
                noise_sigma = 0.06

                info_col, pop_col = st.columns([1.8, 1.0], gap="small")
                with info_col:
                    st.caption(f"Preset aktif: **{CONDITION_LABELS[cond_key]}**")
                with pop_col:
                    if cond_key != "normal":
                        with st.popover("Atur intensitas", width="stretch"):
                            if cond_key == "blur":
                                blur_sigma = st.slider("Blur Gaussian (σ)", 0.2, 2.5, 1.0, 0.1)
                            elif cond_key == "redup":
                                bright_factor = st.slider("Pengali redup", 0.20, 0.95, 0.65, 0.05)
                            elif cond_key == "terang":
                                bright_factor = st.slider("Pengali terang", 1.05, 2.00, 1.25, 0.05)
                            elif cond_key == "noise":
                                noise_sigma = st.slider("Noise Gaussian (σ)", 0.01, 0.20, 0.06, 0.01)

        if input_img is not None:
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

            left_ws, right_ws = st.columns([1.0, 1.35], gap="medium")

            with left_ws:
                with st.container(border=True):
                    st.markdown('<p class="section-title">Inspeksi Citra &amp; Peta Fitur</p>', unsafe_allow_html=True)
                    st.markdown(f'<p class="section-sub">{input_caption}</p>', unsafe_allow_html=True)
                    fig_grid = build_visual_grid(input_img, degraded, hog_vis, lbp_vis, cond_key)
                    st.pyplot(fig_grid, width="stretch")
                    plt.close(fig_grid)
                    st.caption(
                        "**Catatan visual:** *Blur* melemahkan arah tepi HOG, sedangkan *noise* mengacak pola biner LBP."
                    )

            with right_ws:
                with st.container(border=True):
                    focus_sid = "S3" if "S3" in top3_details else selected_sids[0]
                    focus_row = res_df[res_df["sid"] == focus_sid].iloc[0]

                    if focus_row["is_correct"] is True:
                        badge_html = '<span class="status-ok">Sesuai Label</span>'
                    elif focus_row["is_correct"] is False:
                        badge_html = f'<span class="status-err">Keliru · Asli {letter_map[true_label]}</span>'
                    else:
                        badge_html = '<span class="status-neutral">Citra Unggahan</span>'

                    st.markdown(
                        f"""
                        <div class="pred-card">
                            <div class="pred-left">
                                <div class="pred-letter">{focus_row['Prediksi']}</div>
                                <div>
                                    <div class="pred-meta-label">Prediksi Fokus · {MODEL_SPECS[focus_sid]['name']}</div>
                                    <div class="pred-meta-val">Margin {focus_row['Margin Top-1']:.3f} · {focus_row['Waktu CPU (ms)']:.2f} ms CPU</div>
                                </div>
                            </div>
                            <div>{badge_html}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    st.markdown('<p class="section-title">Komparasi Prediksi S1–S4</p>', unsafe_allow_html=True)
                    display_cols = ["Skenario", "Prediksi", "Status", "Margin Top-1", "Gap 1–2", "Waktu CPU (ms)"]
                    st.dataframe(
                        res_df[display_cols].style.map(status_style, subset=["Status"]),
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "Skenario": st.column_config.TextColumn("Model", width="medium"),
                            "Prediksi": st.column_config.TextColumn("Huruf", width="small"),
                            "Status": st.column_config.TextColumn("Status", width="small"),
                            "Margin Top-1": st.column_config.NumberColumn("Margin Top-1", format="%.3f"),
                            "Gap 1–2": st.column_config.NumberColumn("Gap 1–2", format="%.3f"),
                            "Waktu CPU (ms)": st.column_config.NumberColumn("Total (ms)", format="%.2f"),
                        },
                    )

                    with st.expander("Rincian waktu ekstraksi vs prediksi"):
                        st.dataframe(
                            res_df[["Skenario", "ext_ms", "pred_ms", "Waktu CPU (ms)"]],
                            width="stretch",
                            hide_index=True,
                            column_config={
                                "ext_ms": st.column_config.NumberColumn("Ekstraksi (ms)", format="%.2f"),
                                "pred_ms": st.column_config.NumberColumn("Prediksi SVM (ms)", format="%.2f"),
                                "Waktu CPU (ms)": st.column_config.NumberColumn("Total (ms)", format="%.2f"),
                            },
                        )

                    st.markdown(
                        f'<p class="section-title" style="margin-top:0.75rem;">Top-3 Kandidat · {MODEL_SPECS[focus_sid]["name"]}</p>',
                        unsafe_allow_html=True,
                    )
                    top3_df = pd.DataFrame(top3_details[focus_sid])
                    fig_bar = px.bar(
                        top3_df,
                        x="Skor Margin",
                        y="Huruf",
                        orientation="h",
                        text="Skor Margin",
                        color_discrete_sequence=[SCENARIO_COLORS[MODEL_SPECS[focus_sid]["name"]]],
                    )
                    fig_bar.update_traces(texttemplate="%{text:.3f}", textposition="outside", cliponaxis=False)
                    fig_bar.update_layout(
                        yaxis={"categoryorder": "total ascending", "title": None},
                        xaxis={"title": "Skor decision_function (bukan probabilitas)"},
                        height=195,
                        margin=dict(l=8, r=42, t=8, b=28),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        showlegend=False,
                    )
                    st.plotly_chart(style_fig(fig_bar), width="stretch", config={"displayModeBar": False})
        elif input_mode == "Unggah Gambar" and uploaded is None:
            st.markdown(
                '<div class="empty-state"><b>Belum ada citra</b>'
                "Unggah PNG/JPG tangan pada panel di atas untuk melihat peta fitur dan prediksi S1–S4."
                "</div>",
                unsafe_allow_html=True,
            )

# =============================================================================
# TAB 2: DASHBOARD EVALUASI & KETAHANAN
# =============================================================================
with tab2:
    s3_norm = eval_df[(eval_df["skenario"] == "S3") & (eval_df["kondisi"] == "normal")]
    s3_acc = float(s3_norm["akurasi"].iloc[0]) * 100 if not s3_norm.empty else 90.17
    s3_f1 = float(s3_norm["macro_f1"].iloc[0]) * 100 if not s3_norm.empty else 89.73
    s3_size = model_sizes_kb.get("S3", 294.7)
    s4_size = model_sizes_kb.get("S4", 2410.1)
    size_ratio = s4_size / s3_size if s3_size > 0 else 8.18

    st.caption(f"Evaluasi penuh pada **7.172 citra uji** (24 kelas) · Sumber: {eval_source}")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Model Terbaik", "S3 (HOG+LBP)", "C = 0.1 · 1.456 fitur", border=True, delta_color="off")
    k2.metric("Akurasi Normal (S3)", f"{s3_acc:.2f}%", f"Macro F1: {s3_f1:.2f}%", border=True, delta_color="off")
    k3.metric("Ukuran Berkas S3", f"{s3_size:.1f} KB", f"S4 PCA: {size_ratio:.1f}× lebih besar", border=True, delta_color="off")
    k4.metric("Durasi Evaluasi", "36,4 dtk", "5 kondisi × 4 model (CPU)", border=True, delta_color="off")

    plot_df = eval_df.copy()
    plot_df["Macro F1 (%)"] = plot_df["macro_f1"] * 100.0
    plot_df["Akurasi (%)"] = plot_df["akurasi"] * 100.0
    plot_df["Label Skenario"] = plot_df["skenario"].map(lambda s: MODEL_SPECS[s]["name"])
    plot_df["Kondisi"] = pd.Categorical(
        plot_df["kondisi"].map(CONDITION_SHORT),
        categories=[CONDITION_SHORT[c] for c in CONDITIONS],
        ordered=True,
    )
    plot_df = plot_df.sort_values(["skenario", "Kondisi"])

    ch1, ch2 = st.columns([1.2, 1.0], gap="medium")

    with ch1:
        with st.container(border=True):
            st.markdown('<p class="section-title">Ketahanan Macro F1 pada 5 Kondisi</p>', unsafe_allow_html=True)
            st.markdown('<p class="section-sub">S3 teratas pada 4 kondisi; seluruh model anjlok tajam pada Gaussian noise.</p>', unsafe_allow_html=True)
            fig_line = px.line(
                plot_df,
                x="Kondisi",
                y="Macro F1 (%)",
                color="Label Skenario",
                markers=True,
                color_discrete_map=SCENARIO_COLORS,
                hover_data={"Akurasi (%)": ":.2f", "Macro F1 (%)": ":.2f"},
            )
            fig_line.update_traces(line=dict(width=2.6), marker=dict(size=8))
            fig_line.update_layout(
                xaxis_title=None,
                yaxis_title="Macro F1 (%)",
                yaxis_range=[0, 100],
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None),
                height=340,
                margin=dict(l=12, r=12, t=28, b=12),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(style_fig(fig_line), width="stretch", config={"displayModeBar": False})

    with ch2:
        with st.container(border=True):
            st.markdown('<p class="section-title">Trade-off: Ukuran File vs Macro F1</p>', unsafe_allow_html=True)
            st.markdown('<p class="section-sub">S4 (PCA) mengecilkan fitur 70,3%, tetapi memperbesar file ~8×.</p>', unsafe_allow_html=True)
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
                color_discrete_map=SCENARIO_COLORS,
                hover_data={"Akurasi (%)": ":.2f", "Dimensi Fitur": True, "Ukuran Model (KB)": True},
            )
            fig_scatter.update_traces(textposition="top center", textfont=dict(size=12))
            fig_scatter.update_layout(
                xaxis_title="Ukuran Model (KB, skala log)",
                yaxis_title="Macro F1 Normal (%)",
                yaxis_range=[55, 97],
                height=340,
                margin=dict(l=12, r=18, t=28, b=12),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
            )
            st.plotly_chart(style_fig(fig_scatter), width="stretch", config={"displayModeBar": False})

    with st.container(border=True):
        st.markdown('<p class="section-title">Penurunan Macro F1 terhadap Kondisi Normal (ΔF1)</p>', unsafe_allow_html=True)
        st.markdown('<p class="section-sub">Nilai dalam poin persentase (semakin kecil berarti semakin tahan).</p>', unsafe_allow_html=True)
        pivot_f1 = plot_df.pivot(index="Label Skenario", columns="kondisi", values="Macro F1 (%)")[list(CONDITIONS)]
        delta_df = pd.DataFrame({"Model": pivot_f1.index, "Normal (%)": pivot_f1["normal"].values})
        for c in ("blur", "redup", "terang", "noise"):
            delta_df[f"Δ {CONDITION_SHORT[c]}"] = (pivot_f1["normal"] - pivot_f1[c]).values
        delta_cols = [c for c in delta_df.columns if c.startswith("Δ")]
        delta_max = max(float(delta_df[delta_cols].max().max()), 1.0)
        st.dataframe(
            delta_df.style.background_gradient(cmap="Reds", subset=delta_cols, vmin=0, vmax=delta_max),
            width="stretch",
            hide_index=True,
            column_config={
                "Normal (%)": st.column_config.ProgressColumn("Normal (%)", min_value=0, max_value=100, format="%.2f%%"),
                "Δ Blur": st.column_config.NumberColumn("Δ Blur (poin)", format="%.2f"),
                "Δ Redup": st.column_config.NumberColumn("Δ Redup (poin)", format="%.2f"),
                "Δ Terang": st.column_config.NumberColumn("Δ Terang (poin)", format="%.2f"),
                "Δ Noise": st.column_config.NumberColumn("Δ Noise (poin)", format="%.2f"),
            },
        )

    with st.container(border=True):
        hdr_l, hdr_r = st.columns([1.4, 1.0])
        with hdr_l:
            st.markdown('<p class="section-title">Confusion Matrix &amp; F1 Per Huruf (Kondisi Normal)</p>', unsafe_allow_html=True)
            st.markdown('<p class="section-sub">Diurutkan dari huruf dengan skor F1 terendah.</p>', unsafe_allow_html=True)
        with hdr_r:
            cm_sid = st.segmented_control(
                "Pilih skenario",
                options=["S3", "S1", "S4", "S2"],
                default="S3",
                label_visibility="collapsed",
            )
            if cm_sid is None:
                cm_sid = "S3"

        err_col1, err_col2 = st.columns([1.2, 1.0], gap="large")
        with err_col1:
            cm_img = find_file(f"confusion_matrix_{cm_sid}_normal.png", [RESULTS_DIR, BASE_DIR])
            if cm_img is not None:
                st.image(str(cm_img), caption=f"Confusion Matrix {MODEL_SPECS[cm_sid]['name']} (Normal)", width="stretch")
            else:
                st.info(f"Gambar `results/confusion_matrix_{cm_sid}_normal.png` belum tersedia.")

        with err_col2:
            rep_df = load_classification_report(cm_sid)
            if rep_df is not None:
                letter_rows = rep_df.loc[[idx for idx in rep_df.index if len(str(idx)) == 1]].copy()
                letter_rows.index.name = "Huruf"
                letter_rows = letter_rows.reset_index().sort_values("f1-score", ascending=True)
                lowest3 = " · ".join(
                    f"**{row['Huruf']}** ({row['f1-score']:.2f})" for _, row in letter_rows.head(3).iterrows()
                )
                st.markdown(f"3 huruf tersulit ({cm_sid}): {lowest3}")
                st.dataframe(
                    letter_rows[["Huruf", "precision", "recall", "f1-score", "support"]],
                    width="stretch",
                    hide_index=True,
                    height=370,
                    column_config={
                        "Huruf": st.column_config.TextColumn("Huruf", width="small"),
                        "precision": st.column_config.NumberColumn("Precision", format="%.3f"),
                        "recall": st.column_config.NumberColumn("Recall", format="%.3f"),
                        "f1-score": st.column_config.ProgressColumn("F1-Score", min_value=0.0, max_value=1.0, format="%.3f"),
                        "support": st.column_config.NumberColumn("Sampel", format="%d"),
                    },
                )
                st.caption("Huruf **M, N, dan E** mirip di resolusi 28×28 (kepalan jari terlipat); **V dan W** berbeda di satu jari.")
            else:
                st.info(f"File `results/classification_report_{cm_sid}_normal.csv` tidak ditemukan.")

# =============================================================================
# TAB 3: METODOLOGI & REPRODUKSIBILITAS
# =============================================================================
with tab3:
    st.markdown('<p class="section-title">Alur Eksperimen Terkontrol</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Seluruh konfigurasi memakai dataset, split validasi, dan pengklasifikasi LinearSVC yang sama.</p>', unsafe_allow_html=True)

    p1, p2, p3, p4 = st.columns(4)
    pipeline_steps = [
        (p1, "1", "Dataset Resmi", "Sign Language MNIST: 27.455 citra latih & 7.172 citra uji, 24 kelas huruf statis A–Y (tanpa J & Z), 28×28 grayscale."),
        (p2, "2", "Split & Anti-Leakage", "Validasi terstratifikasi 20% (seed 42) murni dari data latih. StandardScaler & PCA hanya di-fit pada data latih."),
        (p3, "3", "Fitur & Linear SVM", "S1 (HOG 1.296), S2 (LBP 160 grid 4×4), S3 (fusi 1.456), dan S4 (fusi + PCA 95% / 433 komponen)."),
        (p4, "4", "Uji 5 Kondisi", "Normal, blur Gaussian (σ=1,0), redup (×0,65), terang (×1,25 + clip), dan noise Gaussian (σ=0,06)."),
    ]
    for col_obj, num, title, body in pipeline_steps:
        with col_obj:
            with st.container(border=True):
                st.markdown(
                    f'<div class="step-num">{num}</div>'
                    f'<div class="step-title">{title}</div>'
                    f'<p class="step-body">{body}</p>',
                    unsafe_allow_html=True,
                )

    st.write("")
    info_l, info_r = st.columns(2, gap="medium")
    with info_l:
        with st.container(border=True):
            st.markdown('<p class="section-title">Reproduksibilitas Code Ocean &amp; Kode Sumber</p>', unsafe_allow_html=True)
            st.markdown(
                f"- **Capsule ID:** `7997775`\n"
                f"- **Provisional DOI:** `{CODE_OCEAN_DOI}`\n"
                f"- **Durasi Reproducible Run:** ~36,4 detik (CPU)\n"
                f"- **Status Kurasi:** Menunggu verifikasi kurator Code Ocean (2–3 hari kerja)"
            )
            btn_l, btn_r = st.columns(2)
            btn_l.link_button("Buka Code Ocean (DOI)", CODE_OCEAN_URL, type="primary", width="stretch")
            btn_r.link_button("Buka Repo GitHub", GITHUB_URL, width="stretch")

    with info_r:
        with st.container(border=True):
            st.markdown('<p class="section-title">Batasan Domain &amp; Transparansi</p>', unsafe_allow_html=True)
            st.markdown(
                "- Dilatih pada citra tangan terpotong rapi (28×28 latar homogen), belum ditujukan untuk *webcam* bebas.\n"
                "- Penurunan >53 poin pada *Gaussian noise* menunjukkan perlunya *denoising* atau *noise augmentation* sebelum pemakaian lapangan.\n"
                "- Hanya mencakup alfabet ASL statis; belum mencakup SIBI, BISINDO, serta huruf dinamis **J** dan **Z**."
            )

    with st.container(border=True):
        st.markdown('<p class="section-title">Ringkasan Artefak Model Terpasang</p>', unsafe_allow_html=True)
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
        st.dataframe(
            pd.DataFrame(spec_rows),
            width="stretch",
            hide_index=True,
            column_config={
                "Dimensi Fitur": st.column_config.NumberColumn("Dimensi Fitur", format="%d"),
                "C Terpilih": st.column_config.NumberColumn("C", format="%.1f"),
                "Ukuran Model (KB)": st.column_config.NumberColumn("Ukuran (KB)", format="%.1f"),
            },
        )