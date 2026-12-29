import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
import mne
from mne.datasets import eegbci
from mne.io import read_raw_edf
from mne.decoding import CSP

np.random.seed(42)

print("1. Loading cached motor imagery epochs for 10 subjects (PhysioNet EEGBCI)...")
subj_data = []
for subj in range(1, 11):
    files = eegbci.load_data(subjects=subj, runs=[4, 6, 8, 10, 12, 14], update_path=True, verbose=False)
    raws = [read_raw_edf(f, preload=True, verbose=False) for f in files]
    raw = mne.concatenate_raws(raws)
    raw.filter(8., 30., fir_design='firwin', verbose=False)
    picks = list((8, 9, 10, 11, 12, 13, 14, 15))
    events, _ = mne.events_from_annotations(raw, verbose=False)
    ep = mne.Epochs(raw, events, event_id={'T1': 2, 'T2': 3}, tmin=0.5, tmax=2.5, picks=picks, baseline=None, preload=True, verbose=False)
    subj_data.append((ep.get_data(), ep.events[:, -1] - 2))

class FastLIFSpikingNet:
    def __init__(self, n_in, n_out=2, steps=25, tau=0.85, v_th=1.0, ch_drop=0.0):
        self.W = np.random.uniform(-0.1, 0.1, (n_in, n_out))
        self.b = np.zeros(n_out)
        self.steps, self.tau, self.v_th, self.ch_drop = steps, tau, v_th, ch_drop

    def encode_spikes(self, X, rng):
        rates = 1.0 / (1.0 + np.exp(-np.clip(X, -10, 10)))
        return (rng.random((len(X), self.steps, X.shape[1])) < rates[:, None, :]).astype(float)

    def forward_spikes(self, spikes):
        N, T, _ = spikes.shape
        V = np.zeros((N, len(self.b)))
        out_spikes = np.zeros((N, len(self.b)))
        for t in range(T):
            V = self.tau * V + (spikes[:, t, :] @ self.W + self.b)
            fired = (V >= self.v_th).astype(float)
            out_spikes += fired
            V[fired > 0] = 0.0
        return out_spikes / T

    def fit(self, X, y, epochs=90, lr=0.1):
        rng = np.random.default_rng(42)
        for _ in range(epochs):
            perm = rng.permutation(len(X))
            xb, yb = X[perm].copy(), y[perm]
            if self.ch_drop > 0:
                xb *= (rng.random(xb.shape) > self.ch_drop).astype(float)
            sp = self.encode_spikes(xb, rng)
            logits = self.forward_spikes(sp) * 4.0
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            target = np.zeros_like(probs); target[np.arange(len(yb)), yb] = 1.0
            err = (target - probs) / len(yb)
            self.W += lr * (sp.mean(axis=1).T @ err)
            self.b += lr * err.sum(axis=0)

    def predict(self, X, seed=123):
        rng = np.random.default_rng(seed)
        return np.argmax(self.forward_spikes(self.encode_spikes(X, rng)), axis=1)

# Shared blind variance-based fault detector (zero test-set leakage)
def detect_faulty_channels(trial_epoch, tr_var, mult=2.5):
    ch_vars = np.var(trial_epoch, axis=1)
    bad_mask = ch_vars > (tr_var * mult)
    return np.where(bad_mask)[0], np.where(~bad_mask)[0]

severities = np.linspace(0.0, 1.0, 9)
res_mean = {"std": [], "mask": [], "drop": [], "eni": []}
res_std = {"std": [], "mask": [], "drop": [], "eni": []}

print("2. Training Session-to-Session CSP + LIF-SNN models (calibration-only statistics)...")
sub_models = []
for X_raw, y_raw in subj_data:
    split = int(len(X_raw) * 0.6)
    X_tr, y_tr = X_raw[:split], y_raw[:split]
    X_te, y_te = X_raw[split:], y_raw[split:]

    csp = CSP(n_components=4, reg='ledoit_wolf', log=True, norm_trace=False)
    F_tr = csp.fit_transform(X_tr, y_tr)
    mu, sd = F_tr.mean(axis=0), F_tr.std(axis=0) + 1e-6
    F_tr_z = (F_tr - mu) / sd

    # Calibration-only channel variance, noise scale, and cross-covariance
    tr_var = np.median(np.var(X_tr, axis=2), axis=0)
    tr_ch_std = np.sqrt(tr_var)
    cov_tr = np.array([np.cov(ep) for ep in X_tr])

    m_std = FastLIFSpikingNet(4, ch_drop=0.0); m_std.fit(F_tr_z, y_tr)
    m_drop = FastLIFSpikingNet(4, ch_drop=0.25); m_drop.fit(F_tr_z, y_tr)
    sub_models.append((csp, mu, sd, tr_var, tr_ch_std, cov_tr, X_te, y_te, m_std, m_drop))

print("\nLoss | Std CSP-SNN (c1%) | Zero-Mask (c1%)   | Ch-Dropout (c1%)  | ENI-CSP (c1%)     | Wilcoxon p (ENI vs Mask)")
print("-" * 112)

for sev_idx, sev in enumerate(severities):
    s_std, s_mask, s_drop, s_eni = [], [], [], []
    p1_std, p1_mask, p1_drop, p1_eni = [], [], [], []

    for s_id, (csp, mu, sd, tr_var, tr_ch_std, cov_tr, X_te, y_te, m_std, m_drop) in enumerate(sub_models):
        rng = np.random.default_rng(500 + sev_idx * 50 + s_id)
        X_c = X_te.copy()
        dead = rng.choice(8, size=4, replace=False)
        if sev > 0:
            # Noise scaled strictly by calibration channel std (no test-set leakage)
            noise = rng.normal(0, 1.0, size=(len(X_te), 4, X_te.shape[2])) * (tr_ch_std[dead][None, :, None] * 4.5)
            X_c[:, dead, :] = X_c[:, dead, :] * (1.0 - sev) + sev * noise

        # 1. Standard CSP-SNN
        F_std = (csp.transform(X_c) - mu) / sd
        pred_std = m_std.predict(F_std)
        s_std.append(np.mean(pred_std == y_te) * 100.0)
        p1_std.append(np.mean(pred_std == 1) * 100.0)

        # 2. Channel-Dropout CSP-SNN
        pred_drop = m_drop.predict(F_std)
        s_drop.append(np.mean(pred_drop == y_te) * 100.0)
        p1_drop.append(np.mean(pred_drop == 1) * 100.0)

        # 3. Zero-Masking & 4. Associative ENI-CSP (using shared blind detector)
        X_m, X_e = X_c.copy(), X_c.copy()
        C_mean = cov_tr.mean(axis=0)
        for i in range(len(X_c)):
            bad_idx, good_idx = detect_faulty_channels(X_c[i], tr_var, mult=2.5)
            if len(bad_idx) > 0:
                X_m[i, bad_idx, :] = 0.0
                if len(good_idx) >= 2:
                    C_gg = C_mean[np.ix_(good_idx, good_idx)] + 0.05 * np.trace(C_mean) / 8 * np.eye(len(good_idx))
                    C_gb = C_mean[np.ix_(good_idx, bad_idx)]
                    W_wave = np.linalg.solve(C_gg, C_gb)
                    X_e[i, bad_idx, :] = W_wave.T @ X_e[i, good_idx, :]

        # Safe log-variance handling for Zero-Mask (avoiding log(0) warnings via tiny floor)
        F_m = (csp.transform(X_m + 1e-12 * np.random.randn(*X_m.shape)) - mu) / sd
        pred_mask = m_std.predict(F_m)
        s_mask.append(np.mean(pred_mask == y_te) * 100.0)
        p1_mask.append(np.mean(pred_mask == 1) * 100.0)

        F_e = (csp.transform(X_e) - mu) / sd
        pred_eni = m_std.predict(F_e)
        s_eni.append(np.mean(pred_eni == y_te) * 100.0)
        p1_eni.append(np.mean(pred_eni == 1) * 100.0)

    for k, arr in zip(["std", "mask", "drop", "eni"], [s_std, s_mask, s_drop, s_eni]):
        res_mean[k].append(np.mean(arr))
        res_std[k].append(np.std(arr))

    diff = np.array(s_eni) - np.array(s_mask)
    if np.any(diff != 0):
        _, p_val = wilcoxon(s_eni, s_mask)
    else:
        p_val = 1.0

    print(f"{int(sev*100):3d}% | {res_mean['std'][-1]:4.1f}±{res_std['std'][-1]:4.1f}% ({np.mean(p1_std):2.0f}%) | "
          f"{res_mean['mask'][-1]:4.1f}±{res_std['mask'][-1]:4.1f}% ({np.mean(p1_mask):2.0f}%) | "
          f"{res_mean['drop'][-1]:4.1f}±{res_std['drop'][-1]:4.1f}% ({np.mean(p1_drop):2.0f}%) | "
          f"{res_mean['eni'][-1]:4.1f}±{res_std['eni'][-1]:4.1f}% ({np.mean(p1_eni):2.0f}%) | p = {p_val:.4f}")

plt.figure(figsize=(10.5, 6.2))
x = severities * 100
for k, col, mk, ls, lbl in [
    ("std", "red", "o", "--", "Standard CSP-LIF-SNN (Baseline)"),
    ("drop", "blue", "^", "-.", "Channel-Dropout CSP-SNN"),
    ("mask", "orange", "d", ":", "Zero-Masking CSP-SNN (Shared Detector)"),
    ("eni", "green", "s", "-", "Associative ENI-CSP-SNN (Waveform Reconstruction)"),
]:
    m, s = np.array(res_mean[k]), np.array(res_std[k])
    plt.plot(x, m, color=col, marker=mk, linestyle=ls, linewidth=2.5 if k=="eni" else 1.8, label=lbl)
    plt.fill_between(x, m - (s / np.sqrt(10)), m + (s / np.sqrt(10)), color=col, alpha=0.10)

plt.title('Zero-Leakage Session-to-Session Motor Imagery Resilience Under 50% Random Sensor Loss (N=10)', fontsize=10.5)
plt.xlabel('Corrupted Sensor Severity Across 4 of 8 EEG Electrodes (%)')
plt.ylabel('Classification Accuracy (% ± 1 SEM)')
plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
plt.savefig('eni_csp_final_benchmark.png', dpi=160)
print("\nDone! Rigorous zero-leakage plot saved: C:\\Frankenstein_ENI\\eni_csp_final_benchmark.png")
