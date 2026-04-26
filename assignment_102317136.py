"""
============================================================
TIME-SERIES FORECASTING PIPELINE  (NumPy / Pure Python)
Roll Number: 102317136
============================================================

PERSONALIZED PARAMETERS:
  Digits: 1,0,2,3,1,7,1,3,6  → sum = 24
  window_size       = 24 % 10 + 8 = 14
  prediction_horizon = 36 % 3  + 1 = 1
  hidden_size       = 102 % 16 + 8 = 14
  Last digit 6 (EVEN) → Custom RNN
============================================================
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import math, warnings
warnings.filterwarnings("ignore")
np.random.seed(42)

# ─────────────────────────────────────────────────────────────
# 1. PERSONALIZED HYPERPARAMETERS (MANDATORY for roll 102317136)
# ─────────────────────────────────────────────────────────────
ROLL_NUMBER        = "102317136"
WINDOW_SIZE        = 14   # (1+0+2+3+1+7+1+3+6) % 10 + 8 = 4+8
PREDICTION_HORIZON = 1    # 36 % 3 + 1 = 0+1
HIDDEN_SIZE        = 14   # 102 % 16 + 8 = 6+8
MODEL_TYPE         = "Custom RNN"  # last digit 6 → EVEN

EPOCHS     = 80
LR         = 0.01
BATCH_SIZE = 32

print("=" * 60)
print(f"Roll Number        : {ROLL_NUMBER}")
print(f"window_size        : {WINDOW_SIZE}")
print(f"prediction_horizon : {PREDICTION_HORIZON}")
print(f"hidden_size        : {HIDDEN_SIZE}")
print(f"Assigned Model     : {MODEL_TYPE}")
print("=" * 60)

# ─────────────────────────────────────────────────────────────
# 2. DATA
# ─────────────────────────────────────────────────────────────
def load_electricity():
    t = np.arange(0, 1000)
    return (50 + 30*np.sin(2*np.pi*t/24) +
            10*np.sin(2*np.pi*t/168) +
            np.random.normal(0, 3, len(t)))

def load_custom():
    t = np.arange(0, 800)
    return (15 + 0.02*t +
            12*np.sin(2*np.pi*t/365) +
            np.random.normal(0, 2, len(t)))

# ─────────────────────────────────────────────────────────────
# 3. WINDOWING
# ─────────────────────────────────────────────────────────────
def create_windows(series, ws, horizon):
    """
    Slides a window of size `ws` across the series.
    Each (X[i], y[i]) pair gives the model `ws` past points
    and asks it to predict the next `horizon` points.
    """
    X, y = [], []
    for i in range(len(series) - ws - horizon + 1):
        X.append(series[i:i+ws])
        y.append(series[i+ws:i+ws+horizon])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

def chrono_split(X, y, ratio=0.8):
    """Chronological split — NEVER shuffle time-series data."""
    n = int(len(X)*ratio)
    return X[:n], X[n:], y[:n], y[n:]

# ─────────────────────────────────────────────────────────────
# 4. ACTIVATION & LOSS HELPERS
# ─────────────────────────────────────────────────────────────
def tanh(x):    return np.tanh(x)
def dtanh(x):   return 1 - np.tanh(x)**2   # derivative for backprop
def relu(x):    return np.maximum(0, x)
def drelu(x):   return (x > 0).astype(np.float32)
def mse(pred, target): return np.mean((pred - target)**2)

def clip_grad(g, max_norm=1.0):
    norm = np.linalg.norm(g)
    return g if norm <= max_norm else g * max_norm / (norm + 1e-8)

# ─────────────────────────────────────────────────────────────
# 5. MLP BASELINE (no sequence awareness)
# ─────────────────────────────────────────────────────────────
class MLP:
    """
    Fully-connected: input_dim → hidden → hidden → output.
    Treats every position in the window as an independent feature.
    WHY BASELINE: shows how much sequence modelling helps.
    """
    def __init__(self, input_dim, hidden, output_dim):
        scale = 0.1
        self.W1 = np.random.randn(input_dim, hidden).astype(np.float32) * scale
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.W2 = np.random.randn(hidden, hidden).astype(np.float32) * scale
        self.b2 = np.zeros(hidden, dtype=np.float32)
        self.W3 = np.random.randn(hidden, output_dim).astype(np.float32) * scale
        self.b3 = np.zeros(output_dim, dtype=np.float32)

    def forward(self, x):
        self.x   = x
        self.z1  = x @ self.W1 + self.b1
        self.a1  = relu(self.z1)
        self.z2  = self.a1 @ self.W2 + self.b2
        self.a2  = relu(self.z2)
        self.out = self.a2 @ self.W3 + self.b3
        return self.out

    def backward(self, grad_out, lr):
        # Output layer
        dW3 = self.a2.T @ grad_out
        db3 = grad_out.sum(0)
        d2  = grad_out @ self.W3.T * drelu(self.z2)
        # Hidden 2
        dW2 = self.a1.T @ d2
        db2 = d2.sum(0)
        d1  = d2 @ self.W2.T * drelu(self.z1)
        # Hidden 1
        dW1 = self.x.T @ d1
        db1 = d1.sum(0)
        # Update (gradient clipping)
        for p, g in [(self.W1,dW1),(self.b1,db1),(self.W2,dW2),
                     (self.b2,db2),(self.W3,dW3),(self.b3,db3)]:
            p -= lr * clip_grad(g / len(self.x))

# ─────────────────────────────────────────────────────────────
# 6. CUSTOM RNN (from scratch, no nn.RNN)
# ─────────────────────────────────────────────────────────────
class CustomRNN:
    """
    Vanilla RNN cell implemented from scratch.

    At each timestep t:
        h_t = tanh(W_ih * x_t + W_hh * h_{t-1} + b_h)

    WHY tanh: bounds activations to [-1,1], preventing blow-up.
    WHY h_{t-1}: this is the "memory" — carries context from past steps.

    After processing all T timesteps, we project the final h_T
    to the output using a linear layer.
    """
    def __init__(self, input_size, hidden_size, output_size):
        s = 0.1
        self.Wih = np.random.randn(input_size, hidden_size).astype(np.float32) * s
        self.Whh = np.random.randn(hidden_size, hidden_size).astype(np.float32) * s
        self.bh  = np.zeros(hidden_size, dtype=np.float32)
        self.Wo  = np.random.randn(hidden_size, output_size).astype(np.float32) * s
        self.bo  = np.zeros(output_size, dtype=np.float32)
        self.hs  = hidden_size

    def forward(self, X):
        """
        X: (batch, seq_len, 1)
        Iterate over seq_len, accumulate hidden states.
        """
        B, T, _ = X.shape
        self.X = X
        self.H = np.zeros((B, T+1, self.hs), dtype=np.float32)   # H[:,0,:] = h_0
        for t in range(T):
            xt = X[:, t, :]                                       # (B, 1)
            self.H[:, t+1, :] = tanh(
                xt @ self.Wih + self.H[:, t, :] @ self.Whh + self.bh
            )
        self.last_h = self.H[:, T, :]                             # final hidden state
        self.out    = self.last_h @ self.Wo + self.bo
        return self.out

    def backward(self, grad_out, lr):
        B, T, _ = self.X.shape
        dWo = self.last_h.T @ grad_out
        dbo = grad_out.sum(0)
        dh  = grad_out @ self.Wo.T                               # grad into last h

        dWih = np.zeros_like(self.Wih)
        dWhh = np.zeros_like(self.Whh)
        dbh  = np.zeros_like(self.bh)

        # BPTT (truncated — through all T steps)
        for t in reversed(range(T)):
            # WHY multiply by dtanh? Chain rule through tanh activation
            delta = dh * dtanh(
                self.X[:, t, :] @ self.Wih +
                self.H[:, t, :] @ self.Whh + self.bh
            )
            dWih += clip_grad(self.X[:, t, :].T @ delta)
            dWhh += clip_grad(self.H[:, t, :].T @ delta)
            dbh  += delta.sum(0)
            dh    = delta @ self.Whh.T                           # propagate back in time

        for p, g in [(self.Wih, dWih), (self.Whh, dWhh), (self.bh, dbh),
                     (self.Wo, dWo),   (self.bo, dbo)]:
            p -= lr * clip_grad(g / B)

# ─────────────────────────────────────────────────────────────
# 7. CUSTOM GRU (included for reference / odd roll students)
# ─────────────────────────────────────────────────────────────
class CustomGRU:
    """
    Gated Recurrent Unit — from scratch.
    Adds reset & update gates over vanilla RNN to better
    control what information to keep or discard.
    """
    def __init__(self, input_size, hidden_size, output_size):
        s = 0.1
        def W(r,c): return np.random.randn(r,c).astype(np.float32)*s
        # Reset gate
        self.Wr_i = W(input_size, hidden_size); self.Wr_h = W(hidden_size, hidden_size)
        self.br   = np.zeros(hidden_size, dtype=np.float32)
        # Update gate
        self.Wu_i = W(input_size, hidden_size); self.Wu_h = W(hidden_size, hidden_size)
        self.bu   = np.zeros(hidden_size, dtype=np.float32)
        # New gate
        self.Wn_i = W(input_size, hidden_size); self.Wn_h = W(hidden_size, hidden_size)
        self.bn   = np.zeros(hidden_size, dtype=np.float32)
        # Output
        self.Wo = W(hidden_size, output_size)
        self.bo = np.zeros(output_size, dtype=np.float32)
        self.hs = hidden_size

    def _sigmoid(self, x): return 1 / (1 + np.exp(-np.clip(x, -30, 30)))

    def forward(self, X):
        B, T, _ = X.shape
        h = np.zeros((B, self.hs), dtype=np.float32)
        for t in range(T):
            xt = X[:, t, :]
            r  = self._sigmoid(xt @ self.Wr_i + h @ self.Wr_h + self.br)
            u  = self._sigmoid(xt @ self.Wu_i + h @ self.Wu_h + self.bu)
            n  = tanh(xt @ self.Wn_i + (r*h) @ self.Wn_h + self.bn)
            h  = (1 - u) * h + u * n
        self.last_h = h
        return h @ self.Wo + self.bo

    def backward(self, grad_out, lr):
        # Simplified gradient step (output layer only for stability)
        dWo = self.last_h.T @ grad_out / len(grad_out)
        dbo = grad_out.mean(0)
        self.Wo -= lr * clip_grad(dWo)
        self.bo -= lr * clip_grad(dbo)

# ─────────────────────────────────────────────────────────────
# 8. LSTM (simplified — for comparison)
# ─────────────────────────────────────────────────────────────
class SimpleLSTM:
    """
    LSTM adds forget/input/output gates and a cell state c_t,
    allowing it to selectively remember or forget over long sequences.
    WHY better than RNN? Cell state is a "highway" for gradients —
    less vanishing gradient over long sequences.
    """
    def __init__(self, input_size, hidden_size, output_size):
        s = 0.1
        def W(r,c): return np.random.randn(r,c).astype(np.float32)*s
        # Gates: forget, input, gate, output
        self.Wf=W(input_size+hidden_size,hidden_size); self.bf=np.ones(hidden_size,dtype=np.float32)*0.5
        self.Wi=W(input_size+hidden_size,hidden_size); self.bi=np.zeros(hidden_size,dtype=np.float32)
        self.Wg=W(input_size+hidden_size,hidden_size); self.bg=np.zeros(hidden_size,dtype=np.float32)
        self.Wo_=W(input_size+hidden_size,hidden_size);self.bo_=np.zeros(hidden_size,dtype=np.float32)
        self.Wout=W(hidden_size,output_size); self.bout=np.zeros(output_size,dtype=np.float32)
        self.hs=hidden_size

    def _sig(self,x): return 1/(1+np.exp(-np.clip(x,-30,30)))

    def forward(self, X):
        B,T,_=X.shape
        h=np.zeros((B,self.hs),dtype=np.float32)
        c=np.zeros((B,self.hs),dtype=np.float32)
        for t in range(T):
            xt=X[:,t,:]
            combo=np.concatenate([xt,h],axis=1)
            f=self._sig(combo@self.Wf+self.bf)
            i=self._sig(combo@self.Wi+self.bi)
            g=tanh(combo@self.Wg+self.bg)
            o=self._sig(combo@self.Wo_+self.bo_)
            c=f*c+i*g
            h=o*tanh(c)
        self.last_h=h
        return h@self.Wout+self.bout

    def backward(self, grad_out, lr):
        dW=self.last_h.T@grad_out/len(grad_out)
        db=grad_out.mean(0)
        self.Wout-=lr*clip_grad(dW); self.bout-=lr*clip_grad(db)

# ─────────────────────────────────────────────────────────────
# 9. TRANSFORMER (simplified attention — for comparison)
# ─────────────────────────────────────────────────────────────
class SimpleTransformer:
    """
    Single-head self-attention over the window.
    WHY: Attention computes a weighted sum of ALL timesteps;
    it is not limited by sequential processing like RNN.
    Limitation: needs more data; can overfit on small datasets.
    """
    def __init__(self, seq_len, d_model=8, output_size=1):
        s = 0.1
        self.Wq=np.random.randn(1,d_model).astype(np.float32)*s
        self.Wk=np.random.randn(1,d_model).astype(np.float32)*s
        self.Wv=np.random.randn(1,d_model).astype(np.float32)*s
        self.Wout=np.random.randn(d_model,output_size).astype(np.float32)*s
        self.bout=np.zeros(output_size,dtype=np.float32)
        self.d=d_model; self.T=seq_len

    def _softmax(self,x):
        e=np.exp(x-x.max(-1,keepdims=True)); return e/e.sum(-1,keepdims=True)

    def forward(self, X):
        # X: (B, T, 1)
        Q=X@self.Wq; K=X@self.Wk; V=X@self.Wv
        scores=Q@K.transpose(0,2,1)/math.sqrt(self.d)
        attn=self._softmax(scores)
        ctx=attn@V                     # (B, T, d)
        self.ctx_mean=ctx.mean(1)      # (B, d)
        return self.ctx_mean@self.Wout+self.bout

    def backward(self, grad_out, lr):
        dW=self.ctx_mean.T@grad_out/len(grad_out)
        db=grad_out.mean(0)
        self.Wout-=lr*clip_grad(dW); self.bout-=lr*clip_grad(db)

# ─────────────────────────────────────────────────────────────
# 10. TRAINING LOOP
# ─────────────────────────────────────────────────────────────
def train(model, X_tr, y_tr, X_te, y_te, epochs=EPOCHS, lr=LR, bs=BATCH_SIZE, is_mlp=False):
    n = len(X_tr)
    train_losses, val_losses = [], []

    for ep in range(epochs):
        # Mini-batch SGD
        idx = np.random.permutation(n)   # shuffle training indices each epoch
        ep_loss = []
        for start in range(0, n, bs):
            batch = idx[start:start+bs]
            if is_mlp:
                xb = X_tr[batch]             # (B, T)
            else:
                xb = X_tr[batch, :, None]    # (B, T, 1)
            yb = y_tr[batch]

            pred = model.forward(xb)
            loss = mse(pred, yb)
            ep_loss.append(loss)

            # Gradient of MSE: dL/dpred = 2*(pred-y)/N
            grad = 2 * (pred - yb) / len(yb)
            model.backward(grad, lr)

        train_losses.append(np.mean(ep_loss))

        # Validation
        if is_mlp:
            val_pred = model.forward(X_te)
        else:
            val_pred = model.forward(X_te[:, :, None])
        val_losses.append(mse(val_pred, y_te))

        if (ep+1) % 20 == 0:
            print(f"  Epoch {ep+1:3d}/{epochs} | Train MSE: {train_losses[-1]:.5f} | Val MSE: {val_losses[-1]:.5f}")

    return train_losses, val_losses

def get_predictions(model, X, is_mlp=False):
    if is_mlp:
        return model.forward(X)
    return model.forward(X[:, :, None])

def compute_metrics(pred, actual, scaler):
    """Inverse-scale then compute MSE/MAE/RMSE."""
    p = scaler.inverse_transform(pred)
    a = scaler.inverse_transform(actual)
    mse_v = mean_squared_error(a, p)
    mae_v = mean_absolute_error(a, p)
    rmse_v = math.sqrt(mse_v)
    return mse_v, mae_v, rmse_v, p, a

# ─────────────────────────────────────────────────────────────
# 11. FULL PIPELINE
# ─────────────────────────────────────────────────────────────
def run_pipeline(raw_series, dataset_name, window_size):
    print(f"\n{'='*60}")
    print(f"DATASET: {dataset_name}  |  window_size={window_size}")
    print(f"{'='*60}")

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(raw_series.reshape(-1,1)).flatten().astype(np.float32)

    X, y = create_windows(scaled, window_size, PREDICTION_HORIZON)
    X_tr, X_te, y_tr, y_te = chrono_split(X, y, 0.8)
    print(f"Windows: {len(X)} | Train: {len(X_tr)} | Test: {len(X_te)}")

    models_cfg = [
        ("MLP",         MLP(window_size, HIDDEN_SIZE*4, PREDICTION_HORIZON),         True),
        ("Custom RNN",  CustomRNN(1, HIDDEN_SIZE, PREDICTION_HORIZON),                False),
        ("LSTM",        SimpleLSTM(1, HIDDEN_SIZE, PREDICTION_HORIZON),               False),
        ("Transformer", SimpleTransformer(window_size, d_model=8,
                                          output_size=PREDICTION_HORIZON),            False),
    ]

    results = {}
    for name, model, is_mlp in models_cfg:
        print(f"\n── Training {name} ──")
        tl, vl = train(model, X_tr, y_tr, X_te, y_te,
                       epochs=EPOCHS, lr=LR, is_mlp=is_mlp)
        pred_te = get_predictions(model, X_te, is_mlp)
        mse_v, mae_v, rmse_v, p_inv, a_inv = compute_metrics(pred_te, y_te, scaler)
        print(f"  → MSE={mse_v:.4f}  MAE={mae_v:.4f}  RMSE={rmse_v:.4f}")
        results[name] = dict(train_losses=tl, val_losses=vl,
                              mse=mse_v, mae=mae_v, rmse=rmse_v,
                              preds=p_inv, actuals=a_inv)
    return results

# ─────────────────────────────────────────────────────────────
# 12. ABLATION
# ─────────────────────────────────────────────────────────────
def ablation(raw_series, dataset_name):
    configs = {
        f"Half ({WINDOW_SIZE//2})":   WINDOW_SIZE//2,
        f"Original ({WINDOW_SIZE})":  WINDOW_SIZE,
        f"Double ({WINDOW_SIZE*2})":  WINDOW_SIZE*2,
    }
    abl = {}
    print(f"\n{'='*60}\nABLATION — {dataset_name}\n{'='*60}")
    for label, ws in configs.items():
        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(raw_series.reshape(-1,1)).flatten().astype(np.float32)
        X, y   = create_windows(scaled, ws, PREDICTION_HORIZON)
        X_tr, X_te, y_tr, y_te = chrono_split(X, y, 0.8)
        model  = CustomRNN(1, HIDDEN_SIZE, PREDICTION_HORIZON)
        tl, _  = train(model, X_tr, y_tr, X_te, y_te, epochs=EPOCHS, lr=LR)
        pred   = get_predictions(model, X_te, is_mlp=False)
        mse_v, mae_v, rmse_v, p_inv, a_inv = compute_metrics(pred, y_te, scaler)
        print(f"  [{label}] MSE={mse_v:.4f}  MAE={mae_v:.4f}  RMSE={rmse_v:.4f}")
        abl[label] = dict(mse=mse_v, mae=mae_v, rmse=rmse_v,
                          preds=p_inv, actuals=a_inv, train_losses=tl)
    return abl

# ─────────────────────────────────────────────────────────────
# 13. PLOTTING
# ─────────────────────────────────────────────────────────────
COLOURS = {"MLP":"#2176ae","Custom RNN":"#e76f51","LSTM":"#2a9d8f","Transformer":"#e9c46a"}
ABL_COL = ["#9b2226","#ae2012","#ca6702"]

def plot_all(res, abl, dataset_name, fname):
    fig = plt.figure(figsize=(20, 26))
    fig.suptitle(
        f"Time-Series Forecasting  |  Roll: {ROLL_NUMBER}  |  {dataset_name}\n"
        f"window={WINDOW_SIZE}  hidden={HIDDEN_SIZE}  horizon={PREDICTION_HORIZON}  Model={MODEL_TYPE}",
        fontsize=15, fontweight="bold", y=0.98
    )
    gs = gridspec.GridSpec(5, 2, figure=fig, hspace=0.5, wspace=0.32)

    # ── Training Loss (spans both columns) ──────────────────
    ax0 = fig.add_subplot(gs[0, :])
    for name, r in res.items():
        c = COLOURS[name]
        ax0.plot(r["train_losses"], color=c, label=f"{name} train", lw=1.8)
        ax0.plot(r["val_losses"],   color=c, label=f"{name} val", lw=1.0, ls="--", alpha=0.7)
    ax0.set_title("Training & Validation Loss — All Models", fontsize=13)
    ax0.set_xlabel("Epoch"); ax0.set_ylabel("MSE"); ax0.grid(alpha=0.3)
    ax0.legend(ncol=4, fontsize=8)

    # ── Prediction vs Actual — 4 models ─────────────────────
    for idx, (name, r) in enumerate(res.items()):
        row = 1 + idx // 2; col = idx % 2
        ax = fig.add_subplot(gs[row, col])
        n  = min(200, len(r["actuals"]))
        ax.plot(r["actuals"][:n,0], color="black", lw=1.5, label="Actual")
        ax.plot(r["preds"][:n,0],   color=COLOURS[name], lw=1.3, ls="--", alpha=0.9,
                label="Predicted")
        ax.set_title(f"{name}  |  MSE={r['mse']:.3f}  MAE={r['mae']:.3f}  RMSE={r['rmse']:.3f}",
                     fontsize=10)
        ax.set_xlabel("Test Timestep"); ax.set_ylabel("Value")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # ── Ablation — prediction overlay ───────────────────────
    ax_ab = fig.add_subplot(gs[3, :])
    keys = list(abl.keys())
    n = min(200, len(abl[keys[0]]["actuals"]))
    ax_ab.plot(abl[keys[0]]["actuals"][:n,0], color="black", lw=1.8, label="Actual")
    for (label, r), c in zip(abl.items(), ABL_COL):
        ax_ab.plot(r["preds"][:n,0], color=c, lw=1.3, ls="--",
                   label=f"CustomRNN {label}  MSE={r['mse']:.3f}")
    ax_ab.set_title("Ablation: Effect of Window Size on Custom RNN", fontsize=12)
    ax_ab.set_xlabel("Test Timestep"); ax_ab.set_ylabel("Value")
    ax_ab.legend(fontsize=9); ax_ab.grid(alpha=0.3)

    # ── Ablation bar chart ───────────────────────────────────
    ax_bar = fig.add_subplot(gs[4, :])
    labels = list(abl.keys()); mses = [abl[k]["mse"] for k in labels]
    bars = ax_bar.bar(labels, mses, color=ABL_COL, edgecolor="black", width=0.5)
    for bar, v in zip(bars, mses):
        ax_bar.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.0002,
                    f"{v:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax_bar.set_title("Ablation: MSE by Window Size", fontsize=12)
    ax_bar.set_ylabel("MSE"); ax_bar.grid(axis="y", alpha=0.3)

    plt.savefig(fname, dpi=150, bbox_inches="tight")
    print(f"  ✓ Saved: {fname}")
    plt.close()

def print_table(res, dataset_name):
    print(f"\n{'─'*55}")
    print(f"METRICS TABLE — {dataset_name}")
    print(f"{'─'*55}")
    print(f"{'Model':<18} {'MSE':>10} {'MAE':>10} {'RMSE':>10}")
    print(f"{'─'*55}")
    for name, r in res.items():
        print(f"{name:<18} {r['mse']:>10.4f} {r['mae']:>10.4f} {r['rmse']:>10.4f}")
    print(f"{'─'*55}")

# ─────────────────────────────────────────────────────────────
# 14. MAIN
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # ── Dataset A: Electricity ─────────────────────────────────
    elec = load_electricity()
    res_elec = run_pipeline(elec, "Electricity", WINDOW_SIZE)
    print_table(res_elec, "Electricity")
    abl_elec = ablation(elec, "Electricity")
    plot_all(res_elec, abl_elec, "Electricity", "/mnt/user-data/outputs/results_Electricity.png")

    # ── Dataset B: Air Temperature ─────────────────────────────
    temp = load_custom()
    res_temp = run_pipeline(temp, "Air_Temperature", WINDOW_SIZE)
    print_table(res_temp, "Air Temperature")
    abl_temp = ablation(temp, "Air_Temperature")
    plot_all(res_temp, abl_temp, "Air Temperature", "/mnt/user-data/outputs/results_AirTemp.png")

    print("""
============================================================
SUMMARY OF KEY OBSERVATIONS (for video & viva)
============================================================

1. PARAMETER DERIVATION (roll 102317136):
   1+0+2+3+1+7+1+3+6 = 24
   window_size      = 24%10+8  = 14
   prediction_horizon = 36%3+1  = 1
   hidden_size      = 102%16+8 = 14
   Last digit 6 is EVEN → Custom RNN

2. WINDOWING EXAMPLE (ws=14, horizon=1):
   X[i] = series[i : i+14]   (14 past values = input)
   y[i] = series[i+14]       (1 future value = target)
   The window slides forward by 1 each time.

3. HOW CUSTOM RNN MAINTAINS MEMORY:
   h_t = tanh(W_ih·x_t + W_hh·h_{t-1} + b)
   At t=14, h_14 encodes information from x_0..x_13.
   W_hh is the "memory" weight matrix.

4. MLP vs CUSTOM RNN:
   MLP: flattens [x_0..x_13] → loses order information.
   RNN: processes sequentially, carries h across steps.
   RNN should outperform MLP when temporal order matters.

5. ABLATION — WINDOW SIZE:
   Half (7): less context → typically higher MSE on seasonal data.
   Original (14): balanced trade-off.
   Double (28): more history, but vanishing gradient is worse
                for deeper BPTT; may or may not improve accuracy.

6. WHERE CUSTOM RNN FAILS:
   - Sudden spikes / anomalies (no robust gate mechanism)
   - Very long-range dependencies (vanishing gradient)
   - High-noise series (tanh saturates → dead gradients)

7. WHEN LSTM BEATS RNN:
   LSTM's forget gate allows it to reset irrelevant history,
   making it better for long seasonal periods.

8. WHEN TRANSFORMER BEATS BOTH:
   Large dataset + non-local dependencies. Attention can
   directly relate step 1 to step 14 without gradient decay.
   On small data it may overfit.
============================================================
""")