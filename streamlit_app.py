"""
streamlit_app.py
=================

Version web de auto_dashboard.py : l'utilisateur dépose un CSV dans le
navigateur et le dashboard s'affiche instantanément, sans rien installer
de son côté.

Fonctionnalités :
    - Détection automatique des types de colonnes, stats, graphiques
    - Graphiques interactifs (zoom, survol) + téléchargement en PNG
    - Détection d'anomalies (méthode IQR ou Z-score, seuil réglable)
    - Export des données (complètes, nettoyées ou anomalies) en CSV/Excel
    - Export du dashboard complet en PDF (rapport prêt à partager)
    - Design "pro" : thème corporate bleu, cartes, insights automatiques

Lancer en local :
    streamlit run streamlit_app.py

Déploiement : voir README.md (section "Déployer en ligne").
"""

from __future__ import annotations

import io
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# ----------------------------------------------------------------------------
# Palette / thème — corporate clair, monochrome bleu (style rapport financier)
# ----------------------------------------------------------------------------
NAVY = "#0B1F4B"          # titres, texte fort
ACCENT = "#1D4ED8"        # bleu principal (actions, valeurs clés)
ACCENT_DARK = "#1E3A8A"   # bleu foncé (en-têtes de tableau, bordures fortes)
ACCENT_LIGHT = "#DBEAFE"  # bleu très clair (fonds légers)
INK = "#0F172A"
MUTED = "#5B6472"
GRID = "#DCE3EC"
BG_CARD = "#FFFFFF"
BG_PAGE = "#FFFFFF"

# Palette de graphiques : uniquement des nuances de bleu, du plus foncé au plus clair.
PALETTE = ["#0B1F4B", "#1E3A8A", "#1D4ED8", "#2563EB", "#3B82F6", "#60A5FA", "#0C4A6E", "#0369A1"]
CMAP_CORR = "Blues"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

st.set_page_config(page_title="Auto Dashboard", page_icon="▪", layout="wide")

st.markdown(f"""
<link href="https://fonts.googleapis.com/css2?family=Source+Serif+4:wght@600;700&family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
  html, body, [class*="css"] {{ font-family: 'Inter', -apple-system, sans-serif; }}
  .stApp {{ background: {BG_PAGE}; }}

  .app-header {{
    background: {BG_CARD};
    border-bottom: 3px solid {ACCENT_DARK};
    padding: 22px 4px 18px 4px;
    margin-bottom: 24px;
  }}
  .app-header .eyebrow {{
    font-size: 0.72rem; font-weight: 700; letter-spacing: 0.14em;
    text-transform: uppercase; color: {ACCENT};
  }}
  .app-header h1 {{
    margin: 4px 0 4px 0; font-size: 2rem; font-weight: 700; color: {NAVY};
    font-family: 'Source Serif 4', Georgia, serif;
  }}
  .app-header p {{ margin: 0; color: {MUTED}; font-size: 0.92rem; }}

  .section-title {{
    font-size: 0.78rem; font-weight: 700; letter-spacing: 0.08em;
    text-transform: uppercase; color: {ACCENT_DARK};
    margin: 10px 0 14px 0; padding-bottom: 8px;
    border-bottom: 1px solid {GRID};
  }}

  .stat-card {{
    background: {BG_CARD}; border: 1px solid {GRID}; border-radius: 4px;
    padding: 14px 18px; text-align: left;
  }}
  .stat-value {{ font-size: 1.4rem; font-weight: 700; color: {NAVY}; }}
  .stat-label {{ font-size: 0.72rem; color: {MUTED}; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }}

  div[data-testid="stMetric"] {{
    background: {BG_CARD}; border: 1px solid {GRID}; border-radius: 4px;
    padding: 12px 16px;
  }}
  div[data-testid="stMetricLabel"] {{ color: {MUTED}; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  div[data-testid="stMetricValue"] {{ color: {NAVY}; font-weight: 700; }}

  .chart-card {{
    background: {BG_CARD}; border: 1px solid {GRID}; border-radius: 4px;
    padding: 10px 12px 4px 12px; margin-bottom: 14px;
  }}

  .insight-item {{
    background: {BG_CARD}; border-left: 3px solid {ACCENT_DARK}; border-top: 1px solid {GRID};
    border-right: 1px solid {GRID}; border-bottom: 1px solid {GRID};
    border-radius: 2px; padding: 10px 14px; margin-bottom: 8px;
    font-size: 0.88rem; color: {INK};
  }}
  .insight-item b {{ color: {NAVY}; }}

  .app-footer {{
    text-align: center; color: {MUTED}; font-size: 0.76rem;
    margin-top: 30px; padding-top: 14px; border-top: 1px solid {GRID};
  }}

  .stButton>button, .stDownloadButton>button {{
    border-radius: 3px; font-weight: 600; border-color: {ACCENT_DARK}; color: {ACCENT_DARK};
  }}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Logique de détection / stats (identique à auto_dashboard.py)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_csv(file_bytes: bytes, sep: str | None) -> pd.DataFrame:
    for enc in ["utf-8-sig", "utf-8", "latin-1"]:
        try:
            buf = io.BytesIO(file_bytes)
            if sep:
                return pd.read_csv(buf, sep=sep, encoding=enc)
            return pd.read_csv(buf, sep=None, engine="python", encoding=enc)
        except Exception:
            continue
    raise RuntimeError("Impossible de lire ce fichier CSV (encodage ou séparateur non reconnu).")


def detect_column_types(df: pd.DataFrame, max_categorical: int) -> dict:
    numeric_cols, datetime_cols, categorical_cols, text_cols = [], [], [], []
    for col in df.columns:
        series = df[col]
        if pd.api.types.is_numeric_dtype(series):
            numeric_cols.append(col)
            continue
        if pd.api.types.is_datetime64_any_dtype(series):
            datetime_cols.append(col)
            continue
        if series.dtype == object or pd.api.types.is_string_dtype(series):
            sample = series.dropna().astype(str).head(50)
            if len(sample) > 0:
                parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
                if parsed.notna().mean() > 0.8:
                    df[col] = pd.to_datetime(series, errors="coerce", format="mixed")
                    datetime_cols.append(col)
                    continue
        nunique = series.nunique(dropna=True)
        if nunique <= max_categorical:
            categorical_cols.append(col)
        else:
            text_cols.append(col)
    return {"numeric": numeric_cols, "datetime": datetime_cols,
            "categorical": categorical_cols, "text": text_cols}


def column_stats_rows(df: pd.DataFrame, types: dict) -> list[dict]:
    rows = []
    for col in df.columns:
        series = df[col]
        missing_pct = round(series.isna().mean() * 100, 1)
        nunique = series.nunique(dropna=True)
        if col in types["numeric"]:
            kind, detail = "Numérique", (
                f"min {series.min():.2f} · moy {series.mean():.2f} · "
                f"médiane {series.median():.2f} · max {series.max():.2f}"
            )
        elif col in types["datetime"]:
            kind = "Temporelle"
            valid = series.dropna()
            detail = f"{valid.min().date()} → {valid.max().date()}" if len(valid) else "—"
        elif col in types["categorical"]:
            kind = "Catégorielle"
            top = series.value_counts().head(1)
            detail = f"{nunique} valeurs · top : {top.index[0]} ({top.iloc[0]})" if len(top) else "—"
        else:
            kind, detail = "Texte libre", f"{nunique} valeurs distinctes"
        rows.append({"Colonne": col, "Type": kind, "Uniques": nunique,
                      "Manquant (%)": missing_pct, "Détail": detail})
    return rows


def generate_insights(df: pd.DataFrame, types: dict) -> list[str]:
    """Quelques observations automatiques, présentées comme des lignes de
    constat (label + texte) pour un rendu proche d'un rapport d'analyse."""
    insights = []

    n_rows, n_cols = df.shape
    dup = int(df.duplicated().sum())
    if dup > 0:
        pct = dup / max(n_rows, 1) * 100
        insights.append(f"**Doublons —** {dup} lignes dupliquées détectées ({pct:.1f}% du jeu de données).")

    missing = df.isna().mean().sort_values(ascending=False)
    missing = missing[missing > 0]
    if len(missing) > 0:
        top_col, top_pct = missing.index[0], missing.iloc[0] * 100
        insights.append(f"**Complétude —** la colonne « {top_col} » est la plus incomplète ({top_pct:.1f}% de valeurs manquantes).")
    else:
        insights.append("**Complétude —** aucune valeur manquante détectée dans le jeu de données.")

    if len(types["numeric"]) >= 2:
        corr = df[types["numeric"]].corr(numeric_only=True).abs().to_numpy(copy=True)
        np.fill_diagonal(corr, 0)
        corr = pd.DataFrame(corr, index=types["numeric"], columns=types["numeric"])
        if corr.max().max() > 0:
            i, j = np.unravel_index(np.argmax(corr.values), corr.shape)
            col_a, col_b = corr.index[i], corr.columns[j]
            real_corr = df[types["numeric"]].corr(numeric_only=True).loc[col_a, col_b]
            sens = "positive" if real_corr > 0 else "négative"
            insights.append(
                f"**Corrélation —** la plus forte est {sens}, entre « {col_a} » et « {col_b} » (r = {real_corr:.2f})."
            )

    for col in types["categorical"][:1]:
        vc = df[col].value_counts()
        if len(vc) > 0:
            insights.append(
                f"**Catégorie dominante —** dans « {col} », la valeur la plus fréquente est « {vc.index[0]} » "
                f"({vc.iloc[0]} occurrences, {vc.iloc[0] / max(n_rows, 1) * 100:.1f}%)."
            )

    if types["datetime"]:
        col = types["datetime"][0]
        valid = df[col].dropna()
        if len(valid) > 0:
            insights.append(
                f"**Période couverte —** « {col} » va du {valid.min().date()} au {valid.max().date()}."
            )

    return insights


# ----------------------------------------------------------------------------
# Graphiques (retournent une Figure matplotlib, affichée directement par Streamlit)
# ----------------------------------------------------------------------------
def plot_histogram(series: pd.Series, col: str, color: str = ACCENT):
    fig, ax = plt.subplots(figsize=(5, 3))
    data = series.dropna()
    ax.hist(data, bins=min(30, max(5, int(len(data.unique()) ** 0.5) + 5)),
            color=color, alpha=0.88, edgecolor="white")
    ax.set_title(col, fontsize=11, fontweight="bold", loc="left")
    ax.set_ylabel("Fréquence")
    fig.tight_layout()
    return fig


def plot_categorical_bar(series: pd.Series, col: str, color: str = ACCENT):
    counts = series.value_counts().head(10).sort_values()
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.barh(counts.index.astype(str), counts.values, color=color)
    ax.set_title(col, fontsize=11, fontweight="bold", loc="left")
    ax.set_xlabel("Occurrences")
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, numeric_cols: list[str]):
    corr = df[numeric_cols].corr(numeric_only=True)
    # Intensité (couleur) = force de la corrélation ; le signe reste lisible
    # dans les valeurs affichées. Palette 100% bleue (pas de rouge).
    magnitude = corr.abs()
    n = len(numeric_cols)
    fig, ax = plt.subplots(figsize=(1.8 + 0.6 * n, 1 + 0.6 * n))
    im = ax.imshow(magnitude, cmap=CMAP_CORR, vmin=0, vmax=1)
    ax.set_xticks(range(len(numeric_cols)))
    ax.set_xticklabels(numeric_cols, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(numeric_cols)))
    ax.set_yticklabels(numeric_cols, fontsize=8)
    for i in range(len(numeric_cols)):
        for j in range(len(numeric_cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7,
                     color="white" if magnitude.iloc[i, j] > 0.55 else INK)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Intensité")
    ax.set_title("Corrélations", fontsize=11, fontweight="bold", loc="left")
    fig.tight_layout()
    return fig


def plot_time_series(df: pd.DataFrame, date_col: str, numeric_cols: list[str]):
    valid = df[[date_col] + numeric_cols[:1]].dropna(subset=[date_col])
    if valid.empty:
        return None
    span_days = (valid[date_col].max() - valid[date_col].min()).days
    freq = "D" if span_days <= 120 else ("W" if span_days <= 800 else "MS")
    fig, ax = plt.subplots(figsize=(10, 3))
    if numeric_cols:
        grouped = valid.set_index(date_col)[numeric_cols[0]].resample(freq).mean()
        ax.plot(grouped.index, grouped.values, color=ACCENT, linewidth=2)
        ax.fill_between(grouped.index, grouped.values, color=ACCENT, alpha=0.08)
        ax.set_ylabel(numeric_cols[0])
        ax.set_title(f"{numeric_cols[0]} dans le temps (moyenne, {freq})", fontsize=11, fontweight="bold", loc="left")
    else:
        counts = df.set_index(date_col).resample(freq).size()
        ax.plot(counts.index, counts.values, color=ACCENT, linewidth=2)
        ax.fill_between(counts.index, counts.values, color=ACCENT, alpha=0.08)
        ax.set_ylabel("Nombre de lignes")
        ax.set_title(f"Volume de lignes dans le temps ({freq})", fontsize=11, fontweight="bold", loc="left")
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def fig_to_png_bytes(fig, dpi: int = 180) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


# ----------------------------------------------------------------------------
# Graphiques interactifs (Plotly) — affichage à l'écran (zoom, survol).
# Les fonctions matplotlib ci-dessus restent utilisées pour le PNG et le PDF.
# ----------------------------------------------------------------------------
def _apply_plotly_theme(fig: go.Figure, title: str | None = None, height: int = 320) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Inter, -apple-system, sans-serif", color=INK, size=12),
        title=dict(text=title, font=dict(size=13, color=NAVY), x=0, xanchor="left") if title else None,
        margin=dict(l=10, r=10, t=42 if title else 14, b=10),
        height=height,
        plot_bgcolor="white",
        paper_bgcolor="white",
        showlegend=False,
        hoverlabel=dict(bgcolor="white", font_size=12, font_family="Inter, sans-serif"),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    return fig


def plotly_histogram(series: pd.Series, col: str, color: str = ACCENT) -> go.Figure:
    data = series.dropna()
    nbins = min(30, max(5, int(len(data.unique()) ** 0.5) + 5))
    fig = go.Figure(go.Histogram(
        x=data, nbinsx=nbins, marker_color=color, marker_line_color="white", marker_line_width=0.6,
        hovertemplate="Plage : %{x}<br>Fréquence : %{y}<extra></extra>",
    ))
    fig.update_yaxes(title_text="Fréquence")
    return _apply_plotly_theme(fig, title=col)


def plotly_categorical_bar(series: pd.Series, col: str, color: str = ACCENT) -> go.Figure:
    counts = series.value_counts().head(10).sort_values()
    fig = go.Figure(go.Bar(
        x=counts.values, y=counts.index.astype(str), orientation="h", marker_color=color,
        hovertemplate="%{y} : %{x} occurrences<extra></extra>",
    ))
    fig.update_xaxes(title_text="Occurrences")
    return _apply_plotly_theme(fig, title=col)


def plotly_correlation_heatmap(df: pd.DataFrame, numeric_cols: list[str]) -> go.Figure:
    corr = df[numeric_cols].corr(numeric_only=True)
    magnitude = corr.abs()
    fig = go.Figure(go.Heatmap(
        z=magnitude.values, x=numeric_cols, y=numeric_cols,
        colorscale="Blues", zmin=0, zmax=1,
        text=corr.round(2).values, texttemplate="%{text}",
        textfont=dict(size=11),
        hovertemplate="%{y} ↔ %{x}<br>r = %{text}<extra></extra>",
        colorbar=dict(title="Intensité", thickness=14),
    ))
    fig.update_yaxes(autorange="reversed")
    return _apply_plotly_theme(fig, title="Corrélations", height=max(320, 60 * len(numeric_cols)))


def plotly_time_series(df: pd.DataFrame, date_col: str, numeric_cols: list[str]) -> go.Figure | None:
    valid = df[[date_col] + numeric_cols[:1]].dropna(subset=[date_col])
    if valid.empty:
        return None
    span_days = (valid[date_col].max() - valid[date_col].min()).days
    freq = "D" if span_days <= 120 else ("W" if span_days <= 800 else "MS")
    if numeric_cols:
        grouped = valid.set_index(date_col)[numeric_cols[0]].resample(freq).mean()
        y_title = numeric_cols[0]
        title = f"{numeric_cols[0]} dans le temps (moyenne, {freq})"
    else:
        grouped = df.set_index(date_col).resample(freq).size()
        y_title = "Nombre de lignes"
        title = f"Volume de lignes dans le temps ({freq})"
    fig = go.Figure(go.Scatter(
        x=grouped.index, y=grouped.values, mode="lines", line=dict(color=ACCENT, width=2.4),
        fill="tozeroy", fillcolor="rgba(29, 78, 216, 0.08)",
        hovertemplate="%{x|%d/%m/%Y} : %{y:.2f}<extra></extra>",
    ))
    fig.update_yaxes(title_text=y_title)
    return _apply_plotly_theme(fig, title=title)


def plotly_box_outliers(series: pd.Series, col: str, lower: float, upper: float, color: str = ACCENT) -> go.Figure:
    data = series.dropna()
    fig = go.Figure(go.Box(
        y=data, name=col, marker_color=color, line_color=color,
        boxpoints="outliers", marker=dict(size=4, opacity=0.7),
        hovertemplate="%{y}<extra></extra>",
    ))
    fig.add_hline(y=lower, line_dash="dot", line_color=MUTED, line_width=1,
                   annotation_text="borne basse", annotation_font_size=9, annotation_font_color=MUTED)
    fig.add_hline(y=upper, line_dash="dot", line_color=MUTED, line_width=1,
                   annotation_text="borne haute", annotation_font_size=9, annotation_font_color=MUTED)
    fig.update_xaxes(showticklabels=False)
    return _apply_plotly_theme(fig, title=col)


# ----------------------------------------------------------------------------
# Détection d'anomalies (valeurs aberrantes)
# ----------------------------------------------------------------------------
def detect_outliers(
    df: pd.DataFrame, numeric_cols: list[str], method: str = "iqr", threshold: float = 1.5
) -> tuple[list[dict], pd.Series, dict[str, tuple[float, float]]]:
    """Détecte les valeurs aberrantes par colonne numérique.

    method="iqr"    : bornes = [Q1 - threshold·IQR ; Q3 + threshold·IQR]
    method="zscore"  : bornes = [moyenne - threshold·écart-type ; moyenne + threshold·écart-type]

    Retourne (résumé par colonne, masque combiné des lignes concernées, bornes par colonne).
    """
    summary = []
    combined_mask = pd.Series(False, index=df.index)
    bounds: dict[str, tuple[float, float]] = {}
    for col in numeric_cols:
        s = df[col]
        valid = s.dropna()
        if len(valid) < 4:
            continue
        if method == "zscore":
            mean, std = valid.mean(), valid.std()
            if not std or pd.isna(std):
                continue
            lower, upper = mean - threshold * std, mean + threshold * std
        else:
            q1, q3 = valid.quantile(0.25), valid.quantile(0.75)
            iqr = q3 - q1
            if iqr == 0:
                lower, upper = valid.min(), valid.max()
            else:
                lower, upper = q1 - threshold * iqr, q3 + threshold * iqr
        mask = ((s < lower) | (s > upper)).fillna(False)
        count = int(mask.sum())
        combined_mask |= mask
        summary.append({
            "Colonne": col,
            "Bornes acceptées": f"[{lower:.2f} ; {upper:.2f}]",
            "Valeurs aberrantes": count,
            "% de la colonne": round(count / max(len(valid), 1) * 100, 1),
        })
        bounds[col] = (lower, upper)
    return summary, combined_mask, bounds


def to_excel_bytes(df: pd.DataFrame, sheet_name: str = "Données") -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name[:31] or "Données")
    buf.seek(0)
    return buf.getvalue()


def strip_emoji(text: str) -> str:
    """Retire les émojis (non supportés par les polices de base de reportlab)
    tout en conservant les accents et la ponctuation française."""
    return "".join(
        ch for ch in text
        if not (0x2600 <= ord(ch) <= 0x27BF or 0x1F000 <= ord(ch) <= 0x1FFFF or ord(ch) == 0xFE0F)
    ).strip()


def safe_filename(text: str) -> str:
    keep = "".join(c if c.isalnum() or c in " _-" else "_" for c in text)
    return "_".join(keep.split()).lower()[:60] or "graphique"


# ----------------------------------------------------------------------------
# Export PDF — rapport complet prêt à partager
# ----------------------------------------------------------------------------
def generate_pdf_report(
    title: str,
    df: pd.DataFrame,
    stats_rows: list[dict],
    insights: list[str],
    figures: list[tuple[str, "plt.Figure"]],
    outlier_summary: list[dict] | None = None,
) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        topMargin=1.8 * cm, bottomMargin=1.8 * cm,
        leftMargin=1.8 * cm, rightMargin=1.8 * cm,
    )
    styles = getSampleStyleSheet()
    accent_hex = colors.HexColor(ACCENT)
    accent_dark_hex = colors.HexColor(ACCENT_DARK)

    title_style = ParagraphStyle(
        "ReportTitle", parent=styles["Title"], fontSize=22,
        textColor=accent_dark_hex, spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle", parent=styles["Normal"], fontSize=10,
        textColor=colors.HexColor(MUTED), spaceAfter=18,
    )
    h2_style = ParagraphStyle(
        "H2", parent=styles["Heading2"], fontSize=14,
        textColor=accent_dark_hex, spaceBefore=14, spaceAfter=8,
    )
    body_style = ParagraphStyle("Body", parent=styles["Normal"], fontSize=9.5, leading=13)
    chart_title_style = ParagraphStyle(
        "ChartTitle", parent=styles["Heading3"], fontSize=11,
        textColor=colors.HexColor(INK), spaceBefore=10, spaceAfter=4,
    )

    story = []

    # -- Page de garde ---------------------------------------------------
    story.append(Paragraph(title, title_style))
    story.append(Paragraph(
        f"Rapport généré automatiquement le {datetime.now().strftime('%d/%m/%Y à %H:%M')}",
        subtitle_style,
    ))

    kpi_data = [
        ["Lignes", "Colonnes", "Valeurs manquantes", "Doublons"],
        [
            f"{len(df):,}".replace(",", " "),
            str(df.shape[1]),
            f"{df.isna().sum().sum() / max(df.size, 1) * 100:.1f}%",
            str(int(df.duplicated().sum())),
        ],
    ]
    kpi_table = Table(kpi_data, colWidths=[4 * cm] * 4)
    kpi_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), accent_hex),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 1), (-1, 1), 13),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
        ("TOPPADDING", (0, 0), (-1, 0), 8),
        ("TOPPADDING", (0, 1), (-1, 1), 10),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 10),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor(GRID)),
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor(ACCENT_LIGHT)),
    ]))
    story.append(kpi_table)

    # -- Insights automatiques -------------------------------------------
    if insights:
        story.append(Paragraph("Observations automatiques", h2_style))
        clean_insights = [strip_emoji(i.replace("**", "")) for i in insights]
        for line in clean_insights:
            story.append(Paragraph(f"•  {line}", body_style))
            story.append(Spacer(1, 3))

    # -- Détail des colonnes ----------------------------------------------
    story.append(Paragraph("Détail des colonnes", h2_style))
    table_data = [["Colonne", "Type", "Uniques", "Manquant (%)", "Détail"]]
    for row in stats_rows:
        table_data.append([
            Paragraph(str(row["Colonne"]), body_style),
            row["Type"],
            str(row["Uniques"]),
            f'{row["Manquant (%)"]}%',
            Paragraph(str(row["Détail"]), body_style),
        ])
    col_table = Table(table_data, colWidths=[3.2 * cm, 2.4 * cm, 1.8 * cm, 2.3 * cm, 7.1 * cm], repeatRows=1)
    col_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), accent_dark_hex),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor(GRID)),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(col_table)

    # -- Détection d'anomalies ----------------------------------------------
    if outlier_summary:
        story.append(Paragraph("Détection d'anomalies", h2_style))
        outlier_data = [["Colonne", "Bornes acceptées", "Valeurs aberrantes", "% de la colonne"]]
        for row in outlier_summary:
            outlier_data.append([
                row["Colonne"], row["Bornes acceptées"],
                str(row["Valeurs aberrantes"]), f'{row["% de la colonne"]}%',
            ])
        outlier_table = Table(outlier_data, colWidths=[4 * cm, 5.5 * cm, 3.5 * cm, 3.5 * cm], repeatRows=1)
        outlier_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), accent_dark_hex),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor(GRID)),
            ("ALIGN", (2, 0), (-1, -1), "CENTER"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(outlier_table)

    # -- Graphiques ---------------------------------------------------------
    if figures:
        story.append(PageBreak())
        story.append(Paragraph("Visualisations", h2_style))
        usable_width = A4[0] - 3.6 * cm
        for i, (fig_title, fig) in enumerate(figures):
            png_bytes = fig_to_png_bytes(fig, dpi=170)
            img_reader = io.BytesIO(png_bytes)
            fw, fh = fig.get_size_inches()
            native_w, native_h = fw * 72, fh * 72  # points, at 1:1 print size
            # Fit to the page width, but never upscale a small figure by more
            # than 1.3x (otherwise text/labels look blown-up and pixelated).
            scale = min(usable_width / native_w, 1.3)
            img_w, img_h = native_w * scale, native_h * scale
            max_h = A4[1] - 5 * cm
            if img_h > max_h:
                shrink = max_h / img_h
                img_w, img_h = img_w * shrink, img_h * shrink
            story.append(Paragraph(fig_title, chart_title_style))
            story.append(RLImage(img_reader, width=img_w, height=img_h))
            story.append(Spacer(1, 6))
            if i < len(figures) - 1 and (i + 1) % 2 == 0:
                story.append(PageBreak())

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


# ----------------------------------------------------------------------------
# Interface
# ----------------------------------------------------------------------------
st.markdown("""
<div class="app-header">
  <div class="eyebrow">Rapport d'analyse automatisé</div>
  <h1>Auto Dashboard</h1>
  <p>Dépose un CSV, obtiens un dashboard automatique — analyses, graphiques et rapport PDF générés à la volée.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Paramètres")
    max_categorical = st.slider("Seuil catégoriel (valeurs uniques max)", 5, 50, 20)
    sep_choice = st.selectbox("Séparateur", ["Auto-détecté", ",", ";", "Tabulation (\\t)", "|"])
    sep_map = {",": ",", ";": ";", "Tabulation (\\t)": "\t", "|": "|"}
    sep = sep_map.get(sep_choice)

    st.divider()
    st.subheader("Détection d'anomalies")
    outlier_method_label = st.selectbox(
        "Méthode", ["IQR (écart interquartile)", "Z-score (écart-type)"],
    )
    outlier_method = "iqr" if outlier_method_label.startswith("IQR") else "zscore"
    if outlier_method == "iqr":
        outlier_threshold = st.slider("Seuil (× IQR)", 1.0, 3.0, 1.5, 0.1)
    else:
        outlier_threshold = st.slider("Seuil (× écart-type)", 2.0, 4.0, 3.0, 0.1)

    st.divider()
    st.caption("Chaque graphique est interactif (zoom, survol) et peut aussi être téléchargé en PNG. L'ensemble du dashboard s'exporte en PDF, et les données (complètes, nettoyées ou anomalies) en CSV/Excel.")

uploaded = st.file_uploader("Fichier CSV", type=["csv"])

if uploaded is None:
    st.info("Dépose un fichier CSV pour générer le dashboard.")
    st.stop()

try:
    df = load_csv(uploaded.getvalue(), sep)
except Exception as e:
    st.error(f"Erreur de lecture du CSV : {e}")
    st.stop()

df.columns = [str(c).strip() for c in df.columns]
types = detect_column_types(df, max_categorical)
report_title = f"Dashboard — {uploaded.name.rsplit('.', 1)[0]}"

outlier_summary, outlier_mask, outlier_bounds = (
    detect_outliers(df, types["numeric"], outlier_method, outlier_threshold)
    if types["numeric"] else ([], pd.Series(False, index=df.index), {})
)
total_outlier_rows = int(outlier_mask.sum())

# --- Vue d'ensemble + export PDF ------------------------------------------
top_left, top_right = st.columns([4, 1])
with top_left:
    st.markdown('<div class="section-title">Vue d\'ensemble</div>', unsafe_allow_html=True)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Lignes", f"{len(df):,}".replace(",", " "))
c2.metric("Colonnes", df.shape[1])
missing_global = df.isna().sum().sum() / max(df.size, 1) * 100
c3.metric("Valeurs manquantes", f"{missing_global:.1f}%")
c4.metric("Doublons", int(df.duplicated().sum()))
c5.metric("Mémoire", f"{df.memory_usage(deep=True).sum() / 1024:.1f} Ko")

# --- Insights automatiques --------------------------------------------------
import re as _re

insights = generate_insights(df, types)
if total_outlier_rows > 0:
    method_label = "IQR" if outlier_method == "iqr" else "Z-score"
    insights.append(
        f"**Anomalies —** {total_outlier_rows} lignes contiennent au moins une valeur aberrante "
        f"({total_outlier_rows / max(len(df), 1) * 100:.1f}%, méthode {method_label})."
    )
if insights:
    st.markdown('<div class="section-title">Observations automatiques</div>', unsafe_allow_html=True)
    for line in insights:
        line_html = _re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", line)
        st.markdown(f'<div class="insight-item">{line_html}</div>', unsafe_allow_html=True)

st.divider()

# --- Graphiques -----------------------------------------------------------
st.markdown('<div class="section-title">Visualisations</div>', unsafe_allow_html=True)

figures: list[tuple[str, "plt.Figure"]] = []
interactive_figures: list[tuple[str, go.Figure]] = []

if types["datetime"]:
    fig = plot_time_series(df, types["datetime"][0], types["numeric"])
    ifig = plotly_time_series(df, types["datetime"][0], types["numeric"])
    if fig:
        title = f"Série temporelle — {types['datetime'][0]}"
        figures.append((title, fig))
        interactive_figures.append((title, ifig))
if len(types["numeric"]) >= 2:
    figures.append(("Matrice de corrélation", plot_correlation_heatmap(df, types["numeric"])))
    interactive_figures.append(("Matrice de corrélation", plotly_correlation_heatmap(df, types["numeric"])))
for i, col in enumerate(types["numeric"][:8]):
    color = PALETTE[i % len(PALETTE)]
    figures.append((f"Histogramme — {col}", plot_histogram(df[col], col, color)))
    interactive_figures.append((f"Histogramme — {col}", plotly_histogram(df[col], col, color)))
for i, col in enumerate(types["categorical"][:8]):
    color = PALETTE[i % len(PALETTE)]
    figures.append((f"Répartition — {col}", plot_categorical_bar(df[col], col, color)))
    interactive_figures.append((f"Répartition — {col}", plotly_categorical_bar(df[col], col, color)))

if not figures:
    st.warning("Aucune colonne exploitable pour générer un graphique.")
else:
    cols = st.columns(3)
    for i, ((fig_title, fig), (_, ifig)) in enumerate(zip(figures, interactive_figures)):
        with cols[i % 3]:
            st.markdown('<div class="chart-card">', unsafe_allow_html=True)
            st.plotly_chart(ifig, use_container_width=True, key=f"chart_{i}")
            st.download_button(
                "Télécharger (PNG)",
                data=fig_to_png_bytes(fig),
                file_name=f"{safe_filename(fig_title)}.png",
                mime="image/png",
                key=f"dl_{i}_{safe_filename(fig_title)}",
                use_container_width=True,
            )
            st.markdown('</div>', unsafe_allow_html=True)

st.divider()

# --- Détection d'anomalies ---------------------------------------------------
st.markdown('<div class="section-title">Détection d\'anomalies</div>', unsafe_allow_html=True)

if not types["numeric"]:
    st.info("Aucune colonne numérique disponible pour la détection d'anomalies.")
elif not outlier_summary:
    st.success("Aucune valeur aberrante détectée avec les paramètres actuels.")
else:
    a1, a2 = st.columns(2)
    a1.metric("Lignes avec au moins une anomalie", f"{total_outlier_rows:,}".replace(",", " "))
    a2.metric("% du jeu de données", f"{total_outlier_rows / max(len(df), 1) * 100:.1f}%")

    st.dataframe(pd.DataFrame(outlier_summary), use_container_width=True, hide_index=True)

    flagged_cols = [row["Colonne"] for row in outlier_summary if row["Valeurs aberrantes"] > 0]
    if flagged_cols:
        box_cols = st.columns(3)
        for i, col in enumerate(flagged_cols[:9]):
            with box_cols[i % 3]:
                lower, upper = outlier_bounds[col]
                st.markdown('<div class="chart-card">', unsafe_allow_html=True)
                st.plotly_chart(
                    plotly_box_outliers(df[col], col, lower, upper, PALETTE[i % len(PALETTE)]),
                    use_container_width=True, key=f"box_{i}",
                )
                st.markdown('</div>', unsafe_allow_html=True)

    if total_outlier_rows > 0:
        with st.expander(f"Voir les {total_outlier_rows} lignes concernées"):
            st.dataframe(df[outlier_mask], use_container_width=True)

st.divider()

# --- Export des données -----------------------------------------------------
st.markdown('<div class="section-title">Export des données</div>', unsafe_allow_html=True)

export_options = ["Toutes les lignes"]
if types["numeric"] and total_outlier_rows > 0:
    export_options += ["Sans les valeurs aberrantes", "Uniquement les valeurs aberrantes"]

export_scope = st.selectbox("Jeu de données à exporter", export_options)
if export_scope == "Sans les valeurs aberrantes":
    df_export = df[~outlier_mask]
elif export_scope == "Uniquement les valeurs aberrantes":
    df_export = df[outlier_mask]
else:
    df_export = df

st.caption(f"{len(df_export):,}".replace(",", " ") + " ligne(s) dans la sélection.")
exp1, exp2 = st.columns(2)
exp1.download_button(
    "Télécharger en CSV",
    data=df_export.to_csv(index=False).encode("utf-8-sig"),
    file_name=f"{safe_filename(export_scope)}.csv",
    mime="text/csv",
    use_container_width=True,
)
exp2.download_button(
    "Télécharger en Excel",
    data=to_excel_bytes(df_export, sheet_name=export_scope),
    file_name=f"{safe_filename(export_scope)}.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    use_container_width=True,
)

st.divider()

# --- Détail des colonnes ---------------------------------------------------
st.markdown('<div class="section-title">Détail des colonnes</div>', unsafe_allow_html=True)
stats_rows = column_stats_rows(df, types)
st.dataframe(pd.DataFrame(stats_rows), use_container_width=True, hide_index=True)

with st.expander("Aperçu des données brutes"):
    st.dataframe(df.head(100), use_container_width=True)

# --- Export PDF complet (placé après calcul des graphiques/stats) ----------
with top_right:
    st.write("")
    with st.spinner("Préparation du PDF...", show_time=False):
        pdf_bytes = generate_pdf_report(report_title, df, stats_rows, insights, figures, outlier_summary)
    st.download_button(
        "Rapport PDF",
        data=pdf_bytes,
        file_name=f"{safe_filename(report_title)}.pdf",
        mime="application/pdf",
        use_container_width=True,
    )

st.markdown(
    f'<div class="app-footer">Auto Dashboard · rapport généré le '
    f'{datetime.now().strftime("%d/%m/%Y à %H:%M")}</div>',
    unsafe_allow_html=True,
)
