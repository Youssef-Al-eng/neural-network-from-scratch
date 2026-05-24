import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import time
import threading
from neural_net import (
    NeuralNetwork, train, load_mnist, to_onehot,
    cross_entropy_loss
)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Neural Network From Scratch",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@300;400;500;700&family=DM+Sans:ital,wght@0,300;0,400;0,600;1,400&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #060a12; }

section[data-testid="stSidebar"] {
    background: #0a0f1e !important;
    border-right: 1px solid #1a2540;
}
section[data-testid="stSidebar"] * { color: #b0c4e0 !important; }

.hero-title {
    font-family: 'Fira Code', monospace;
    font-size: 2.6rem;
    font-weight: 700;
    background: linear-gradient(135deg, #00e5ff 0%, #1de9b6 40%, #69ff47 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -2px;
    line-height: 1;
}
.hero-sub {
    color: #3a5070;
    font-family: 'Fira Code', monospace;
    font-size: 0.78rem;
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-top: 4px;
}

.metric-box {
    background: linear-gradient(135deg, #0d1424, #111d35);
    border: 1px solid #1a3050;
    border-left: 3px solid var(--accent);
    border-radius: 10px;
    padding: 14px 18px;
    margin: 6px 0;
}
.metric-box .label {
    font-family: 'Fira Code', monospace;
    font-size: 0.68rem;
    color: #3a5070;
    text-transform: uppercase;
    letter-spacing: 1.5px;
}
.metric-box .value {
    font-family: 'Fira Code', monospace;
    font-size: 1.5rem;
    font-weight: 700;
    color: var(--accent);
    margin-top: 3px;
}

.arch-display {
    background: #0a0f1e;
    border: 1px solid #1a2540;
    border-radius: 10px;
    padding: 16px;
    font-family: 'Fira Code', monospace;
    font-size: 0.8rem;
    color: #4a90a4;
    line-height: 1.8;
}
.arch-layer { color: #00e5ff; }
.arch-dim   { color: #1de9b6; }
.arch-act   { color: #69ff47; }

.section-title {
    font-family: 'Fira Code', monospace;
    font-size: 0.7rem;
    color: #3a5070;
    text-transform: uppercase;
    letter-spacing: 2px;
    border-bottom: 1px solid #1a2540;
    padding-bottom: 6px;
    margin-bottom: 14px;
    margin-top: 20px;
}

div.stButton > button {
    background: linear-gradient(135deg, #00e5ff, #1de9b6) !important;
    color: #060a12 !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Fira Code', monospace !important;
    font-weight: 700 !important;
    font-size: 0.85rem !important;
    letter-spacing: 1px !important;
    padding: 12px 24px !important;
    width: 100% !important;
}
div.stButton > button:hover { opacity: 0.85 !important; }

.plot-wrap {
    background: #0a0f1e;
    border: 1px solid #1a2540;
    border-radius: 12px;
    padding: 4px;
    margin-top: 10px;
}

.status-pill {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 20px;
    font-family: 'Fira Code', monospace;
    font-size: 0.72rem;
    font-weight: 600;
}
.pill-train  { background: #0a2010; color: #69ff47; border: 1px solid #69ff47; }
.pill-val    { background: #0a1520; color: #00e5ff; border: 1px solid #00e5ff; }
.pill-ready  { background: #1a2540; color: #4a90a4; border: 1px solid #4a90a4; }
</style>
""", unsafe_allow_html=True)

# ── Matplotlib theme ──────────────────────────────────────────────────────────
BG    = "#060a12"
PANEL = "#0a0f1e"
GRID  = "#1a2540"
TEXT  = "#4a90a4"
CYAN  = "#00e5ff"
TEAL  = "#1de9b6"
GREEN = "#69ff47"
ORANGE = "#ffb347"
PINK  = "#ff6b9d"

def style_ax(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(BG)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['left','bottom']].set_color(GRID)
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.set_title(title, color="#c8d8f0", fontsize=10, fontweight='bold',
                 pad=8, fontfamily='monospace')
    if xlabel: ax.set_xlabel(xlabel, fontsize=8)
    if ylabel: ax.set_ylabel(ylabel, fontsize=8)
    ax.grid(True, color=GRID, linewidth=0.5, alpha=0.6)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<p style="font-family:Fira Code;font-size:1.1rem;font-weight:700;color:#00e5ff;">⚙ NETWORK CONFIG</p>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Architecture</div>', unsafe_allow_html=True)
    hidden1 = st.selectbox("Hidden Layer 1", [64, 128, 256, 512], index=2)
    hidden2 = st.selectbox("Hidden Layer 2", [0, 64, 128, 256], index=2)
    hidden3 = st.selectbox("Hidden Layer 3", [0, 32, 64, 128], index=0)
    activation = st.selectbox("Hidden Activation", ["relu", "leaky_relu", "sigmoid"], index=0)
    use_bn  = st.checkbox("Batch Normalization", value=True)
    dropout = st.slider("Dropout Rate", 0.0, 0.7, 0.2, step=0.05)

    st.markdown('<div class="section-title">Training</div>', unsafe_allow_html=True)
    optimizer = st.selectbox("Optimizer", ["adam", "sgd"], index=0)
    lr        = st.select_slider("Learning Rate", [1e-4, 5e-4, 1e-3, 5e-3, 1e-2], value=1e-3, format_func=lambda x: f"{x:.0e}")
    epochs    = st.slider("Epochs", 5, 50, 20, step=5)
    batch_sz  = st.selectbox("Batch Size", [32, 64, 128, 256], index=2)
    wd        = st.select_slider("Weight Decay", [0, 1e-5, 1e-4, 1e-3], value=1e-4, format_func=lambda x: f"{x:.0e}" if x else "0")

    st.markdown('<div class="section-title">Data</div>', unsafe_allow_html=True)
    data_frac = st.slider("Training Data %", 10, 100, 100, step=10,
                          help="Use a fraction of MNIST for faster experiments")

    run_btn = st.button("▶  TRAIN NETWORK")

# ── Build architecture description ───────────────────────────────────────────
dims = [784]
acts = []
for h, lbl in [(hidden1, "hidden1"), (hidden2, "hidden2"), (hidden3, "hidden3")]:
    if h > 0:
        dims.append(h)
        acts.append(activation)
dims.append(10)
acts.append("softmax")

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<h1 class="hero-title">🧠 NeuralNet from ∅</h1>', unsafe_allow_html=True)
st.markdown('<p class="hero-sub">pure numpy · backpropagation · mnist · no pytorch · no tensorflow</p>', unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

# ── Architecture display ──────────────────────────────────────────────────────
col_arch, col_info = st.columns([3, 1])
with col_arch:
    arch_lines = []
    param_total = 0
    for i, (d_in, d_out, act) in enumerate(zip(dims[:-1], dims[1:], acts)):
        params = d_in * d_out + d_out
        param_total += params
        arch_lines.append(
            f'<span class="arch-layer">Layer {i+1}</span> '
            f'<span class="arch-dim">[{d_in} → {d_out}]</span>  '
            f'<span class="arch-act">{act}</span>  '
            f'<span style="color:#3a5070"># params: {params:,}</span>'
        )
        if use_bn and act != "softmax":
            arch_lines.append(f'  <span style="color:#ffb347">↳ BatchNorm({d_out})</span>')
        if dropout > 0 and act != "softmax":
            arch_lines.append(f'  <span style="color:#ff6b9d">↳ Dropout(p={dropout})</span>')

    arch_html = "<br>".join(arch_lines)
    arch_html += f'<br><br><span style="color:#3a5070">── Total trainable params: </span><span class="arch-dim">{param_total:,}</span>'
    st.markdown(f'<div class="arch-display">{arch_html}</div>', unsafe_allow_html=True)

with col_info:
    st.markdown(f"""
    <div class="metric-box" style="--accent:#00e5ff">
        <div class="label">Optimizer</div>
        <div class="value">{optimizer.upper()}</div>
    </div>
    <div class="metric-box" style="--accent:#1de9b6">
        <div class="label">Parameters</div>
        <div class="value">{param_total:,}</div>
    </div>
    <div class="metric-box" style="--accent:#69ff47">
        <div class="label">Depth</div>
        <div class="value">{len(dims)-1} layers</div>
    </div>
    """, unsafe_allow_html=True)

# ── State ─────────────────────────────────────────────────────────────────────
if "nn_results" not in st.session_state:
    st.session_state.nn_results = None
if "mnist_data" not in st.session_state:
    st.session_state.mnist_data = None

# ── Train ─────────────────────────────────────────────────────────────────────
if run_btn:
    # Load data (cached in session)
    with st.spinner("Loading MNIST..."):
        if st.session_state.mnist_data is None:
            X_tr, y_tr, X_te, y_te = load_mnist()
            st.session_state.mnist_data = (X_tr, y_tr, X_te, y_te)
        else:
            X_tr, y_tr, X_te, y_te = st.session_state.mnist_data

    # Subset
    n_use = int(len(X_tr) * data_frac / 100)
    idx   = np.random.permutation(len(X_tr))[:n_use]
    X_tr_s, y_tr_s = X_tr[idx], y_tr[idx]

    # Validation split
    split = int(0.9 * len(X_tr_s))
    X_val, y_val = X_tr_s[split:], y_tr_s[split:]
    X_tr_s, y_tr_s = X_tr_s[:split], y_tr_s[:split]

    Y_tr_oh  = to_onehot(y_tr_s)
    Y_val_oh = to_onehot(y_val)
    Y_te_oh  = to_onehot(y_te)

    model = NeuralNetwork(
        layer_dims=dims,
        activations=acts,
        use_batchnorm=use_bn,
        dropout_rate=dropout,
        optimizer=optimizer,
        lr=float(lr),
        weight_decay=float(wd),
    )

    progress_bar = st.progress(0, text="Initializing...")
    status_placeholder = st.empty()

    epoch_data = []

    def epoch_cb(ep, total, hist):
        epoch_data.append({
            "epoch": ep + 1,
            "train_loss": hist["train_loss"][-1],
            "val_loss":   hist["val_loss"][-1],
            "train_acc":  hist["train_acc"][-1],
            "val_acc":    hist["val_acc"][-1],
        })
        pct = (ep + 1) / total
        progress_bar.progress(pct, text=f"Epoch {ep+1}/{total}  |  Train Acc: {hist['train_acc'][-1]*100:.2f}%  |  Val Acc: {hist['val_acc'][-1]*100:.2f}%")

    history = train(model, X_tr_s, Y_tr_oh, X_val, Y_val_oh,
                    epochs=epochs, batch_size=batch_sz, callback=epoch_cb)

    test_acc  = model.evaluate(X_te, Y_te_oh)
    test_preds = model.predict(X_te)

    # Confusion matrix
    cm = np.zeros((10, 10), dtype=int)
    for true, pred in zip(y_te, test_preds):
        cm[true][pred] += 1

    progress_bar.empty()
    st.session_state.nn_results = {
        "history": history,
        "model": model,
        "test_acc": test_acc,
        "test_preds": test_preds,
        "y_te": y_te,
        "X_te": X_te,
        "cm": cm,
        "epoch_data": epoch_data,
    }

# ── Results ───────────────────────────────────────────────────────────────────
res = st.session_state.nn_results
if res is None:
    st.markdown("""
    <div style="text-align:center;padding:70px 40px;background:#0a0f1e;border:1px dashed #1a2540;border-radius:16px;margin-top:20px;">
        <div style="font-family:Fira Code;font-size:3rem;color:#1a2540;">∂L/∂θ = 0</div>
        <div style="color:#3a5070;font-family:Fira Code;font-size:0.82rem;margin-top:12px;">
            Configure your network and click TRAIN to begin
        </div>
        <div style="margin-top:20px;display:flex;justify-content:center;gap:10px;flex-wrap:wrap;">
            <span class="status-pill pill-train">Backprop</span>
            <span class="status-pill pill-val">BatchNorm</span>
            <span class="status-pill pill-ready">Adam</span>
            <span class="status-pill pill-train">Dropout</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

hist     = res["history"]
test_acc = res["test_acc"]
cm       = res["cm"]

# ── Top metrics ───────────────────────────────────────────────────────────────
m1, m2, m3, m4 = st.columns(4)
metrics = [
    ("Test Accuracy",   f"{test_acc*100:.2f}%",           "#00e5ff", ">95% target"),
    ("Final Val Acc",   f"{hist['val_acc'][-1]*100:.2f}%", "#1de9b6", ""),
    ("Final Train Loss",f"{hist['train_loss'][-1]:.4f}",  "#69ff47", ""),
    ("Best Val Loss",   f"{min(hist['val_loss']):.4f}",    "#ffb347", f"ep {np.argmin(hist['val_loss'])+1}"),
]
for col, (label, val, accent, note) in zip([m1, m2, m3, m4], metrics):
    with col:
        st.markdown(f"""
        <div class="metric-box" style="--accent:{accent}">
            <div class="label">{label}</div>
            <div class="value">{val}</div>
            <div style="font-family:Fira Code;font-size:0.65rem;color:#3a5070;margin-top:4px;">{note}</div>
        </div>""", unsafe_allow_html=True)

# ── Plots ─────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
fig = plt.figure(figsize=(18, 10), facecolor=PANEL)
gs  = gridspec.GridSpec(2, 4, figure=fig, hspace=0.45, wspace=0.4)

# 1. Training curves - loss
ax1 = fig.add_subplot(gs[0, :2])
style_ax(ax1, "Loss Curves", "Epoch", "Cross-Entropy Loss")
ax1.plot(hist["train_loss"], color=GREEN, lw=2, label="Train Loss")
ax1.plot(hist["val_loss"],   color=CYAN,  lw=2, label="Val Loss")
best_ep = np.argmin(hist["val_loss"])
ax1.axvline(best_ep, color=TEAL, lw=1, ls="--", alpha=0.6, label=f"Best ep {best_ep+1}")
ax1.legend(facecolor=BG, labelcolor="white", framealpha=0.8, fontsize=9)

# 2. Accuracy curves
ax2 = fig.add_subplot(gs[0, 2:])
style_ax(ax2, "Accuracy Curves", "Epoch", "Accuracy")
ax2.plot([a * 100 for a in hist["train_acc"]], color=GREEN, lw=2, label="Train Acc")
ax2.plot([a * 100 for a in hist["val_acc"]],   color=CYAN,  lw=2, label="Val Acc")
ax2.axhline(test_acc * 100, color=ORANGE, lw=1.5, ls="--", label=f"Test {test_acc*100:.2f}%")
ax2.set_ylabel("Accuracy (%)")
ax2.legend(facecolor=BG, labelcolor="white", framealpha=0.8, fontsize=9)

# 3. Confusion matrix
ax3 = fig.add_subplot(gs[1, :2])
style_ax(ax3, "Confusion Matrix (Test Set)")
from matplotlib.colors import LinearSegmentedColormap
cmap_cm = LinearSegmentedColormap.from_list("cm", [BG, "#0d2540", CYAN])
im = ax3.imshow(cm, cmap=cmap_cm, aspect="auto")
ax3.set_xticks(range(10)); ax3.set_yticks(range(10))
ax3.set_xticklabels(range(10), fontsize=8, color=TEXT)
ax3.set_yticklabels(range(10), fontsize=8, color=TEXT)
ax3.set_xlabel("Predicted", color=TEXT); ax3.set_ylabel("True", color=TEXT)
for i in range(10):
    for j in range(10):
        val = cm[i, j]
        color = "white" if val < cm.max() * 0.5 else "#060a12"
        ax3.text(j, i, str(val), ha="center", va="center", fontsize=7, color=color, fontfamily="monospace")
plt.colorbar(im, ax=ax3, fraction=0.04)

# 4. Per-class accuracy
ax4 = fig.add_subplot(gs[1, 2])
style_ax(ax4, "Per-Class Accuracy", "Digit", "Accuracy (%)")
per_class = [cm[i, i] / cm[i].sum() * 100 if cm[i].sum() > 0 else 0 for i in range(10)]
bar_colors = [GREEN if a >= 95 else CYAN if a >= 90 else ORANGE for a in per_class]
bars = ax4.bar(range(10), per_class, color=bar_colors, alpha=0.85, width=0.6)
ax4.set_xticks(range(10))
ax4.set_xticklabels([str(i) for i in range(10)], color="white", fontsize=8)
ax4.set_ylim(0, 105)
ax4.axhline(95, color=TEAL, lw=1, ls="--", alpha=0.5, label="95% line")
ax4.legend(facecolor=BG, labelcolor="white", fontsize=8)

# 5. Sample predictions
ax5 = fig.add_subplot(gs[1, 3])
ax5.set_facecolor(BG)
ax5.axis("off")
ax5.set_title("Sample Predictions", color="#c8d8f0", fontsize=10,
              fontweight="bold", fontfamily="monospace")

X_te    = res["X_te"]
y_te    = res["y_te"]
preds   = res["test_preds"]
# Pick 16 samples: 8 correct + 8 wrong
correct_idx = np.where(preds == y_te)[0][:8]
wrong_idx   = np.where(preds != y_te)[0][:8]
sample_idx  = np.concatenate([correct_idx, wrong_idx])[:16]

inner_gs = gridspec.GridSpecFromSubplotSpec(4, 4, subplot_spec=gs[1, 3], hspace=0.1, wspace=0.1)
for i, idx in enumerate(sample_idx):
    inn = fig.add_subplot(inner_gs[i // 4, i % 4])
    inn.imshow(X_te[idx].reshape(28, 28), cmap="gray", vmin=0, vmax=1)
    inn.axis("off")
    color = GREEN if preds[idx] == y_te[idx] else PINK
    inn.set_title(f"{preds[idx]}", color=color, fontsize=7, pad=1, fontfamily="monospace")

st.markdown('<div class="plot-wrap">', unsafe_allow_html=True)
st.pyplot(fig, use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

# ── Training log table ────────────────────────────────────────────────────────
st.markdown('<div class="section-title" style="margin-top:24px;">Training Log</div>', unsafe_allow_html=True)
import pandas as pd
df = pd.DataFrame(res["epoch_data"])
df.columns = ["Epoch", "Train Loss", "Val Loss", "Train Acc %", "Val Acc %"]
df["Train Acc %"] = (df["Train Acc %"] * 100).round(2)
df["Val Acc %"]   = (df["Val Acc %"]   * 100).round(2)
df["Train Loss"]  = df["Train Loss"].round(5)
df["Val Loss"]    = df["Val Loss"].round(5)

st.dataframe(
    df.style.background_gradient(subset=["Val Acc %"], cmap="Blues")
           .format({"Train Loss": "{:.5f}", "Val Loss": "{:.5f}",
                    "Train Acc %": "{:.2f}", "Val Acc %": "{:.2f}"}),
    use_container_width=True,
    height=280,
)

st.markdown("<br>", unsafe_allow_html=True)
