import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import (
    f1_score, accuracy_score, roc_auc_score,
    roc_curve, classification_report,
    precision_recall_curve, average_precision_score,
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# ── Config ──────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="G5 — Recommandation de Formation",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

COLORS = {
    "purple": "#7F77DD",
    "teal":   "#1D9E75",
    "coral":  "#D85A30",
    "amber":  "#E8C232",
    "blue":   "#378ADD",
    "gray":   "#888780",
}
ALGO_COLORS = [COLORS["purple"], COLORS["teal"], COLORS["coral"], COLORS["amber"]]
RANDOM_STATE = 42
FEATURES_G5 = [
    "skills_match", "experience_years", "project_budget",
    "freelancer_rate", "availability", "previous_rating",
    "interview_score", "training_score",
]

plt.rcParams.update({
    "figure.facecolor": "none",
    "axes.facecolor": "none",
    "axes.edgecolor": "#cccccc",
    "axes.labelcolor": "#555555",
    "xtick.color": "#777777",
    "ytick.color": "#777777",
    "text.color": "#333333",
    "grid.color": "#eeeeee",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
})

# ── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>

/* ══ FORCE LIGHT THEME — override every Streamlit dark-mode default ══ */

/* App background */
[data-testid="stAppViewContainer"],
[data-testid="stAppViewContainer"] > section,
.main { background-color: #f8f8f7 !important; }

/* ALL text elements — catch everything Streamlit renders */
html, body,
.main *, 
[data-testid="stAppViewContainer"] *,
[data-testid="stMarkdownContainer"] *,
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] h4,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] span,
.stMarkdown p, .stMarkdown li, .stMarkdown span,
.stText, [data-testid="stText"],
[data-testid="stCaptionContainer"] *,
[data-testid="stExpander"] *,
[data-testid="stExpanderDetails"] *,
[data-testid="stMetricValue"],
[data-testid="stMetricLabel"],
.st-emotion-cache-1wivap2,
p, li, span, div, label, h1, h2, h3, h4, h5 {
    color: #1a1a1a !important;
    background-color: transparent !important;
    -webkit-text-fill-color: #1a1a1a !important;
}

/* Widget labels (slider, selectbox, radio...) */
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] span,
[data-testid="stWidgetLabel"] div,
label { color: #1a1a1a !important; background: transparent !important; -webkit-text-fill-color: #1a1a1a !important; }

/* Headings */
h1, h2, h3, h4 { color: #111111 !important; font-weight: 700 !important; }

/* Expander header */
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary * { color: #1a1a1a !important; }

/* Caption / small text */
[data-testid="stCaptionContainer"] p { color: #666666 !important; font-size: 12px !important; }

/* Success / warning / error banners — keep their background, fix text */
[data-testid="stAlert"] * { -webkit-text-fill-color: unset !important; }

/* Dataframe text */
[data-testid="stDataFrame"] * { color: #1a1a1a !important; }

/* Selectbox / dropdown text */
[data-testid="stSelectbox"] * { color: #1a1a1a !important; }

/* Radio buttons */
.stRadio label, .stRadio span { color: #1a1a1a !important; }

/* ══ SIDEBAR ══ */
[data-testid="stSidebar"] { background: #ffffff !important; border-right: 1px solid #e8e8e6; }
[data-testid="stSidebarNav"] { display: none; }
[data-testid="stSidebar"] * { color: #1a1a1a !important; background-color: transparent !important; -webkit-text-fill-color: #1a1a1a !important; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3, [data-testid="stSidebar"] strong { color: #111 !important; }

/* ══ LAYOUT ══ */
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

.kpi-card {
    background: #ffffff;
    border: 1px solid #e4e4e2;
    border-radius: 10px;
    padding: 1rem 1.25rem;
    text-align: center;
}
.kpi-label { font-size: 12px; color: #888; margin-bottom: 4px; font-weight: 500; letter-spacing: .04em; text-transform: uppercase; }
.kpi-value { font-size: 28px; font-weight: 700; }
.kpi-sub   { font-size: 11px; color: #aaa; margin-top: 2px; }

.risk-high {
    background: #fff4f1;
    border: 2px solid #D85A30;
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    text-align: center;
}
.risk-low {
    background: #f0faf5;
    border: 2px solid #1D9E75;
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    text-align: center;
}
.risk-title { font-size: 13px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; margin-bottom: 4px; }
.risk-prob  { font-size: 44px; font-weight: 800; line-height: 1; }
.risk-desc  { font-size: 12px; color: #777; margin-top: 6px; }
.risk-high .risk-title { color: #993C1D; }
.risk-high .risk-prob  { color: #D85A30; }
.risk-low  .risk-title { color: #0F6E56; }
.risk-low  .risk-prob  { color: #1D9E75; }

.rule-box {
    background: #f3f2f0;
    border-left: 4px solid #7F77DD;
    border-radius: 6px;
    padding: .75rem 1rem;
    font-size: 13px;
    color: #444;
    margin-bottom: 1rem;
}
code { background:#eeedf8; color:#533ab7; border-radius:4px; padding:1px 5px; font-size:12px; }

.section-title {
    font-size: 16px;
    font-weight: 700;
    color: #222;
    border-bottom: 2px solid #7F77DD;
    padding-bottom: 6px;
    margin-bottom: 1rem;
}
</style>
""", unsafe_allow_html=True)

# ── Data & models ─────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Chargement des données…")
def load_data():
    for p in [
        Path("freelancer_dataset_performant.csv"),
        Path("big_freelancer_dataset.csv"),
    ]:
        if p.exists():
            return pd.read_csv(p)
    st.error("Fichier CSV introuvable. Placez-le dans le même dossier que app.py.")
    st.stop()

@st.cache_resource(show_spinner="Entraînement des modèles…")
def train_models(df_hash):
    df = load_data()
    df_g5 = df.copy()
    thr = float(df_g5["skills_match"].quantile(0.25))
    df_g5["training_need"] = (
        ((df_g5["accepted"] == 1) & (df_g5["previous_rating"] < 3.0))
        | (df_g5["skills_match"] < thr)
    ).astype(int)

    X = df_g5[FEATURES_G5]
    y = df_g5["training_need"].values
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=RANDOM_STATE)
    tr, te = next(sss.split(X, y))
    X_tr, X_te = X.iloc[tr], X.iloc[te]
    y_tr, y_te = y[tr], y[te]

    n_neg, n_pos = (y_tr == 0).sum(), (y_tr == 1).sum()
    spw = round(n_neg / max(n_pos, 1), 2)

    lr = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE))
    ])
    svm = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", class_weight="balanced", probability=True,
                    C=1.0, gamma="scale", random_state=RANDOM_STATE))
    ])
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=10, min_samples_leaf=2,
        class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
    )
    xgb = XGBClassifier(
        n_estimators=150, max_depth=5, learning_rate=0.08,
        scale_pos_weight=spw, eval_metric="logloss",
        random_state=RANDOM_STATE, n_jobs=-1, early_stopping_rounds=20,
    )

    lr.fit(X_tr, y_tr)
    svm.fit(X_tr, y_tr)
    rf.fit(X_tr, y_tr)
    xgb.fit(X_tr, y_tr, eval_set=[(X_tr, y_tr), (X_te, y_te)], verbose=False)

    models = {"Logistique": lr, "SVM (RBF)": svm, "Random Forest": rf, "XGBoost": xgb}

    results = {}
    for name, m in models.items():
        yp = m.predict(X_te)
        yprob = m.predict_proba(X_te)[:, 1]
        results[name] = {
            "F1": float(f1_score(y_te, yp, zero_division=0)),
            "ROC-AUC": float(roc_auc_score(y_te, yprob)),
            "Accuracy": float(accuracy_score(y_te, yp)),
            "y_pred": yp, "y_prob": yprob,
            "report": classification_report(y_te, yp,
                target_names=["Formation non prioritaire (0)", "Formation recommandee (1)"], zero_division=0),
        }

    evals = xgb.evals_result()
    return {
        "models": models,
        "results": results,
        "X_tr": X_tr, "X_te": X_te,
        "y_tr": y_tr, "y_te": y_te,
        "threshold": thr,
        "spw": spw,
        "scaler": lr.named_steps["scaler"],
        "xgb_evals": evals,
        "df_g5": df_g5,
    }

df_raw = load_data()
data = train_models(hash(str(df_raw.shape)))

models   = data["models"]
results  = data["results"]
X_te     = data["X_te"]
y_te     = data["y_te"]
X_tr     = data["X_tr"]
y_tr     = data["y_tr"]
thr      = data["threshold"]
df_g5    = data["df_g5"]
xgb_evals= data["xgb_evals"]

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎓 Recommandation de Formation")
    st.markdown("---")
    page = st.radio(
        "Navigation",
        ["📊 Vue d'ensemble", "🔮 Recommandation",
         "🤖 Algorithmes", "📈 Comparaison", "🔍 Variables"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown(f"""
    <div style="font-size:13px;color:#333333;">
    <b style="color:#111111;">Dataset</b><br>
    <span style="color:#444444;">{df_raw.shape[0]:,} lignes analysées</span><br>
    <span style="color:#444444;">{df_raw['freelancer_id'].nunique():,} freelancers</span><br><br>
    <b style="color:#111111;">Profils à former (classe 1)</b><br>
    <span style="color:#444444;">{100*df_g5['training_need'].mean():.1f}% des profils</span><br><br>
    <b style="color:#111111;">Seuil skills_match</b><br>
    <span style="color:#444444;">25e percentile = {thr:.4f}</span>
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Vue d'ensemble
# ═══════════════════════════════════════════════════════════════════════════════
if page == "📊 Vue d'ensemble":
    st.markdown("## 🎓 Recommandation de Formation selon les Skills Manquantes")
    st.markdown("""
    <div class="rule-box">
    <b>Définition de la cible</b> — <code>training_need = 1</code> si
    <code>accepted == 1 AND previous_rating &lt; 3.0</code> OU si
    <code>skills_match &lt; 25e percentile</code> &nbsp;·&nbsp; sinon <code>training_need = 0</code>.<br>
    Les profils en classe 1 sont considérés comme prioritaires pour une recommandation de formation.
    </div>
    """, unsafe_allow_html=True)

    best = max(results, key=lambda k: results[k]["F1"])

    c1, c2, c3, c4 = st.columns(4)
    for col, (label, val, sub, color) in zip(
        [c1, c2, c3, c4],
        [
            ("Profils analysés", f"{df_raw.shape[0]:,}", "total dataset", COLORS["purple"]),
            ("Taux profils à former", f"{100*df_g5['training_need'].mean():.1f}%", "classe 1", COLORS["coral"]),
            ("Meilleur F1", f"{results[best]['F1']:.3f}", best, COLORS["teal"]),
            ("Meilleur AUC", f"{results[best]['ROC-AUC']:.3f}", best, COLORS["amber"]),
        ],
    ):
        col.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value" style="color:{color};">{val}</div>
            <div class="kpi-sub">{sub}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="section-title">Distribution des profils à former (`training_need`)</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 3.2))
        counts = df_g5["training_need"].value_counts().sort_index()
        bars = ax.bar(["Peu risqué (0)", "Risqué (1)"], counts.values,
                      color=[COLORS["teal"], COLORS["coral"]], width=0.5, edgecolor="white")
        for b, v in zip(bars, counts.values):
            ax.text(b.get_x() + b.get_width()/2, v + 30, f"{v:,}",
                    ha="center", fontweight="bold", fontsize=11)
        ax.set_ylabel("Nombre de profils")
        ax.set_ylim(0, counts.max() * 1.15)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with col_b:
        st.markdown('<div class="section-title">Espace skills × rating (rouge = risqué)</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 3.2))
        sample = df_g5.sample(min(1500, len(df_g5)), random_state=42)
        colors_sc = sample["training_need"].map({0: COLORS["teal"], 1: COLORS["coral"]})
        ax.scatter(sample["skills_match"], sample["previous_rating"],
                   c=colors_sc, alpha=0.3, s=12)
        ax.axvline(thr, color="black", ls="--", lw=1.2, label=f"Seuil skills={thr:.2f}")
        ax.axhline(3.0, color="gray", ls=":", lw=1.2, label="Rating seuil=3.0")
        ax.set_xlabel("skills_match")
        ax.set_ylabel("previous_rating")
        ax.legend(fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    st.markdown('<div class="section-title">Tableau des algorithmes</div>', unsafe_allow_html=True)
    recap = pd.DataFrame({
        name: {"F1": r["F1"], "ROC-AUC": r["ROC-AUC"], "Accuracy": r["Accuracy"]}
        for name, r in results.items()
    }).T.round(4).sort_values("F1", ascending=False)
    st.dataframe(recap.style.highlight_max(axis=0, color="#e8f5e9"), use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Recommandation
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Recommandation":
    st.markdown("## 🔮 Recommandation de formation")
    st.markdown("""
    <div class="rule-box">
    Ajustez les sliders puis sélectionnez le modèle pour obtenir instantanément la probabilité qu'un profil ait besoin d'une formation.
    </div>
    """, unsafe_allow_html=True)

    col_form, col_result = st.columns([1.4, 1])

    with col_form:
        st.markdown("#### Paramètres du profil")
        skills    = st.slider("skills_match",       0.0, 1.0, 0.60, 0.01)
        rating    = st.slider("previous_rating",    1.0, 5.0, 3.50, 0.1)
        exp       = st.slider("experience_years",   0,   20,  5,    1)
        interview = st.slider("interview_score",    0.0, 100.0, 70.0, 1.0)
        training  = st.slider("training_score",     0.0, 100.0, 65.0, 1.0)
        avail     = st.slider("availability",       0.0, 1.0,  0.80, 0.05)
        rate      = st.slider("freelancer_rate",    10,  200,  60,   5)
        budget    = st.slider("project_budget",     1000, 50000, 10000, 500)

    with col_result:
        st.markdown("#### Modèle")
        model_name = st.selectbox("Algorithme", list(models.keys()), index=2)
        model = models[model_name]

        row = pd.DataFrame([[skills, exp, budget, rate, avail, rating, interview, training]],
                           columns=FEATURES_G5)
        prob = float(model.predict_proba(row)[0][1])
        pred = int(prob >= 0.5)
        pct  = round(prob * 100, 1)

        if pred == 1:
            st.markdown(f"""
            <div class="risk-high">
                <div class="risk-title">⚠ Formation recommandée</div>
                <div class="risk-prob">{pct}%</div>
                <div class="risk-desc">Le profil présente des skills insuffisantes pour le projet cible</div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="risk-low">
                <div class="risk-title">✓ Formation non prioritaire</div>
                <div class="risk-prob">{pct}%</div>
                <div class="risk-desc">Le profil est globalement aligné avec les skills attendues</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        for name_, r_ in results.items():
            row2 = pd.DataFrame([[skills, exp, budget, rate, avail, rating, interview, training]],
                                columns=FEATURES_G5)
            p = models[name_].predict_proba(row2)[0][1]
            st.markdown(f"""
            <div style="display:flex;justify-content:space-between;align-items:center;
                        padding:5px 0;border-bottom:1px solid #eee;font-size:13px;">
                <span style="color:#444;">{name_}</span>
                <span style="font-weight:600;color:{'#D85A30' if p>=.5 else '#1D9E75'};">{p*100:.1f}%</span>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        rule_trig = []
        if skills < thr:
            rule_trig.append(f"skills_match ({skills:.2f}) < seuil ({thr:.2f})")
        if rating < 3.0:
            rule_trig.append(f"previous_rating ({rating}) < 3.0")
        if rule_trig:
            st.warning("Règle déclenchée : " + " | ".join(rule_trig))
        else:
            st.success("Aucune règle de besoin de formation déclenchée sur ce profil.")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Algorithmes
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Algorithmes":
    st.markdown("## 🤖 Algorithmes G5-B → G5-E")

    # G5-B — Logistic Regression coefficients
    st.markdown('<div class="section-title">G5-B — Régression Logistique : coefficients standardisés</div>', unsafe_allow_html=True)
    lr_model  = models["Logistique"]
    coefs = pd.Series(lr_model.named_steps["clf"].coef_[0], index=FEATURES_G5).sort_values()
    fig, ax = plt.subplots(figsize=(8, 3.5))
    bar_colors = [COLORS["coral"] if c > 0 else COLORS["purple"] for c in coefs.values]
    bars = ax.barh(coefs.index, coefs.values, color=bar_colors, edgecolor="white")
    ax.axvline(0, color="black", lw=0.8)
    for bar, val in zip(bars, coefs.values):
        ax.text(val + (0.01 if val >= 0 else -0.01),
                bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center",
                ha="left" if val >= 0 else "right", fontsize=9)
    ax.set_title("Impact de chaque variable sur le besoin de formation (log-odds)\nRouge = augmente le besoin · Bleu = le réduit", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    st.caption(f"F1 = {results['Logistique']['F1']:.4f}  |  ROC-AUC = {results['Logistique']['ROC-AUC']:.4f}")
    with st.expander("Rapport de classification — Logistique"):
        st.text(results["Logistique"]["report"])

    st.divider()

    # G5-C — SVM decision function
    st.markdown('<div class="section-title">G5-C — SVM (RBF) : distribution des scores de décision</div>', unsafe_allow_html=True)
    svm_model = models["SVM (RBF)"]
    dec_scores = svm_model.decision_function(X_te)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.hist(dec_scores[y_te == 0], bins=40, alpha=0.65, color=COLORS["teal"],
            label="Peu risqué (0)", density=True)
    ax.hist(dec_scores[y_te == 1], bins=40, alpha=0.65, color=COLORS["coral"],
            label="Risqué (1)", density=True)
    ax.axvline(0, color="black", ls="--", lw=1.2, label="Frontière de décision")
    ax.set_xlabel("Score de décision SVM")
    ax.set_ylabel("Densité")
    ax.set_title("Séparation entre classes dans l'espace de décision", fontsize=11)
    ax.legend(fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    st.caption(f"F1 = {results['SVM (RBF)']['F1']:.4f}  |  ROC-AUC = {results['SVM (RBF)']['ROC-AUC']:.4f}")
    with st.expander("Rapport de classification — SVM"):
        st.text(results["SVM (RBF)"]["report"])

    st.divider()

    # G5-D — Random Forest PR curve
    st.markdown('<div class="section-title">G5-D — Random Forest : courbe Précision–Rappel</div>', unsafe_allow_html=True)
    y_prob_rf = results["Random Forest"]["y_prob"]
    prec_rf, rec_rf, _ = precision_recall_curve(y_te, y_prob_rf)
    ap_rf = average_precision_score(y_te, y_prob_rf)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(rec_rf, prec_rf, lw=2, color=COLORS["purple"],
            label=f"Random Forest (AP={ap_rf:.3f})")
    baseline = y_te.mean()
    ax.axhline(baseline, color="gray", ls="--", lw=1, label=f"Baseline ({baseline:.2f})")
    ax.fill_between(rec_rf, prec_rf, alpha=0.12, color=COLORS["purple"])
    ax.set_xlabel("Rappel (Recall)")
    ax.set_ylabel("Précision")
    ax.set_title("Plus informative que la ROC sur jeux déséquilibrés", fontsize=11)
    ax.legend(fontsize=10)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    st.caption(f"F1 = {results['Random Forest']['F1']:.4f}  |  ROC-AUC = {results['Random Forest']['ROC-AUC']:.4f}")
    with st.expander("Rapport de classification — Random Forest"):
        st.text(results["Random Forest"]["report"])

    st.divider()

    # G5-E — XGBoost learning curve
    st.markdown('<div class="section-title">G5-E — XGBoost : courbe d\'apprentissage (logloss)</div>', unsafe_allow_html=True)
    train_loss = xgb_evals["validation_0"]["logloss"]
    val_loss   = xgb_evals["validation_1"]["logloss"]
    epochs = range(1, len(train_loss) + 1)
    best_iter = int(np.argmin(val_loss)) + 1
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(epochs, train_loss, lw=2, color=COLORS["purple"], label="Train logloss")
    ax.plot(epochs, val_loss,   lw=2, color=COLORS["coral"],  label="Validation logloss", ls="--")
    ax.axvline(best_iter, color="black", ls=":", lw=1.2, label=f"Meilleure itération : {best_iter}")
    ax.set_xlabel("Itération (n_estimators)")
    ax.set_ylabel("Logloss")
    ax.set_title("Convergence du modèle — détection du surapprentissage", fontsize=11)
    ax.legend(fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    st.caption(f"F1 = {results['XGBoost']['F1']:.4f}  |  ROC-AUC = {results['XGBoost']['ROC-AUC']:.4f}  |  Meilleure itération : {best_iter}")
    with st.expander("Rapport de classification — XGBoost"):
        st.text(results["XGBoost"]["report"])

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — Comparaison
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Comparaison":
    st.markdown("## 📈 G5-F — Comparaison des 4 algorithmes")

    model_names = list(results.keys())
    f1_vals  = [results[m]["F1"]      for m in model_names]
    auc_vals = [results[m]["ROC-AUC"] for m in model_names]
    acc_vals = [results[m]["Accuracy"] for m in model_names]

    c1, c2, c3, c4 = st.columns(4)
    for col, name, color in zip(
        [c1, c2, c3, c4], model_names, ALGO_COLORS
    ):
        col.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">{name}</div>
            <div class="kpi-value" style="font-size:22px;color:{color};">
                F1 {results[name]['F1']:.3f}
            </div>
            <div class="kpi-sub">AUC {results[name]['ROC-AUC']:.3f}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_bar, col_roc = st.columns(2)

    with col_bar:
        st.markdown('<div class="section-title">F1 & ROC-AUC par algorithme</div>', unsafe_allow_html=True)
        x = np.arange(len(model_names))
        w = 0.35
        fig, ax = plt.subplots(figsize=(6, 4))
        b1 = ax.bar(x - w/2, f1_vals,  w, label="F1 (classe risqué)", color=COLORS["purple"], edgecolor="white")
        b2 = ax.bar(x + w/2, auc_vals, w, label="ROC-AUC",            color=COLORS["coral"],  edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, fontsize=9)
        ax.set_ylim(0, 1.1)
        ax.legend(fontsize=10)
        ax.axhline(0.5, color="gray", ls="--", lw=0.8, alpha=0.5)
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax.annotate(f"{h:.3f}", xy=(bar.get_x()+bar.get_width()/2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with col_roc:
        st.markdown('<div class="section-title">Courbes ROC — 4 algorithmes</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 4))
        for name, color in zip(model_names, ALGO_COLORS):
            fpr, tpr, _ = roc_curve(y_te, results[name]["y_prob"])
            auc = results[name]["ROC-AUC"]
            ax.plot(fpr, tpr, lw=2, color=color, label=f"{name} ({auc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4, label="Aléatoire")
        ax.set_xlabel("Faux Positifs (FPR)")
        ax.set_ylabel("Vrais Positifs (TPR)")
        ax.legend(fontsize=8, loc="lower right")
        ax.set_aspect("equal", adjustable="box")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    best = max(results, key=lambda k: results[k]["F1"])
    st.success(f"🏆 **Modèle retenu : {best}** — F1 = {results[best]['F1']:.4f} | ROC-AUC = {results[best]['ROC-AUC']:.4f}")

    st.markdown("### Tableau récapitulatif")
    recap = pd.DataFrame({
        name: {
            "F1 (risqué)": round(results[name]["F1"], 4),
            "ROC-AUC":     round(results[name]["ROC-AUC"], 4),
            "Accuracy":    round(results[name]["Accuracy"], 4),
        }
        for name in model_names
    }).T.sort_values("F1 (risqué)", ascending=False)
    st.dataframe(
        recap.style
        .highlight_max(axis=0, color="#dff0d8")
        .format("{:.4f}"),
        use_container_width=True
    )

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — Variables
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Variables":
    st.markdown("## 🔍 G5-G — Importances des variables")

    rf_model  = models["Random Forest"]
    xgb_model = models["XGBoost"]
    imp_rf  = pd.Series(rf_model.feature_importances_,  index=FEATURES_G5).sort_values()
    imp_xgb = pd.Series(xgb_model.feature_importances_, index=FEATURES_G5).sort_values()

    col_rf, col_xgb = st.columns(2)

    with col_rf:
        st.markdown('<div class="section-title">Random Forest — Gini importance</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 4))
        imp_rf.plot(kind="barh", ax=ax, color=COLORS["purple"], edgecolor="white")
        ax.set_xlabel("Importance")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with col_xgb:
        st.markdown('<div class="section-title">XGBoost — Gain importance</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 4))
        imp_xgb.plot(kind="barh", ax=ax, color=COLORS["amber"], edgecolor="white")
        ax.set_xlabel("Importance")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    st.markdown("### Top 3 variables prédictives")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Random Forest**")
        for feat, val in imp_rf.sort_values(ascending=False).head(3).items():
            st.markdown(f"- `{feat}` : **{val:.4f}**")
    with c2:
        st.markdown("**XGBoost**")
        for feat, val in imp_xgb.sort_values(ascending=False).head(3).items():
            st.markdown(f"- `{feat}` : **{val:.4f}**")

    st.divider()
    st.markdown("### Corrélation features × cible de recommandation (`training_need`)")
    corr = df_g5[FEATURES_G5 + ["training_need"]].corr()["training_need"].drop("training_need").sort_values()
    fig, ax = plt.subplots(figsize=(7, 3.5))
    bar_colors = [COLORS["coral"] if v > 0 else COLORS["purple"] for v in corr.values]
    corr.plot(kind="barh", ax=ax, color=bar_colors, edgecolor="white")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Corrélation de Pearson avec training_need")
    ax.set_title("Variables positivement / négativement corrélées au besoin de formation", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    st.markdown("""
    <div class="rule-box">
    <b>Interprétation métier</b> — <code>skills_match</code> et <code>previous_rating</code> sont les variables
    les plus prédictives du besoin de formation. Un score élevé permet de <b>prioriser les profils</b>
    à accompagner via des formations adaptées. Le modèle peut être déployé en endpoint API (Flask/FastAPI)
    pour générer une recommandation.
    </div>
    """, unsafe_allow_html=True)
