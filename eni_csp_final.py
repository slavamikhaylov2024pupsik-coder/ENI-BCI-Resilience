import numpy as np
import matplotlib.pyplot as plt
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

severities = np.linspace(0.0, 1.0, 9)
res = {"std": [], "mask": [], "drop": [], "eni": []}

print("2. Training Session-to-Session CSP + LIF-SNN models across 10 subjects...")
sub_models = []
for X_raw, y_raw in subj_data:
    split = int(len(X_raw) * 0.6)
    X_tr, y_tr = X_raw[:split], y_raw[:split]
    X_te, y_te = X_raw[split:], y_raw[split:]

    csp = CSP(n_components=4, reg='ledoit_wolf', log=True, norm_trace=False)
    F_tr = csp.fit_transform(X_tr, y_tr)
    mu, sd = F_tr.mean(axis=0), F_tr.std(axis=0) + 1e-6
    F_tr_z = (F_tr - mu) / sd

    # Calibration-only variance threshold and cross-covariance matrix (zero data leakage)
    tr_var = np.median(np.var(X_tr, axis=2), axis=0)
    cov_tr = np.array([np.cov(ep) for ep in X_tr])
    m_std = FastLIFSpikingNet(4, ch_drop=0.0); m_std.fit(F_tr_z, y_tr)
    m_drop = FastLIFSpikingNet(4, ch_drop=0.25); m_drop.fit(F_tr_z, y_tr)
    sub_models.append((csp, mu, sd, tr_var, cov_tr, X_te, y_te, m_std, m_drop))

print("\n4/8 Loss | Std CSP-SNN | Zero-Mask | Ch-Dropout | Associative ENI-CSP")
print("-" * 74)

for sev_idx, sev in enumerate(severities):
    s_std, s_mask, s_drop, s_eni = [], [], [], []
    for s_id, (csp, mu, sd, tr_var, cov_tr, X_te, y_te, m_std, m_drop) in enumerate(sub_models):
        rng = np.random.default_rng(500 + sev_idx * 50 + s_id)
        X_c = X_te.copy()
        dead = rng.choice(8, size=4, replace=False)
        if sev > 0:
            sig_std = np.std(X_te)
            X_c[:, dead, :] = X_c[:, dead, :] * (1.0 - sev) + sev * rng.normal(0, sig_std * 4.5, size=X_c[:, dead, :].shape)

        # 1. Standard CSP-SNN
        F_std = (csp.transform(X_c) - mu) / sd
        s_std.append(np.mean(m_std.predict(F_std) == y_te))

        # 2. Channel-Dropout CSP-SNN
        s_drop.append(np.mean(m_drop.predict(F_std) == y_te))

        # 3. Zero-Masking (blind variance outlier threshold from calibration set)
        X_m = X_c.copy()
        for i in range(len(X_m)):
            bad = np.var(X_m[i], axis=1) > (tr_var * 2.5)
            X_m[i, bad, :] = 0.0
        F_m = (csp.transform(X_m) - mu) / sd
        s_mask.append(np.mean(m_std.predict(F_m) == y_te))

        # 4. Associative ENI-CSP (LMMSE waveform reconstruction from healthy channels)
        X_e = X_c.copy()
        C_mean = cov_tr.mean(axis=0)
        for i in range(len(X_e)):
            bad_idx = np.where(np.var(X_e[i], axis=1) > (tr_var * 2.5))[0]
            good_idx = np.where(np.var(X_e[i], axis=1) <= (tr_var * 2.5))[0]
            if len(bad_idx) > 0 and len(good_idx) >= 2:
                C_gg = C_mean[np.ix_(good_idx, good_idx)] + 0.05 * np.trace(C_mean) / 8 * np.eye(len(good_idx))
                C_gb = C_mean[np.ix_(good_idx, bad_idx)]
                W_wave = np.linalg.solve(C_gg, C_gb)
                X_e[i, bad_idx, :] = W_wave.T @ X_e[i, good_idx, :]
        F_e = (csp.transform(X_e) - mu) / sd
        s_eni.append(np.mean(m_std.predict(F_e) == y_te))

    res["std"].append(np.mean(s_std) * 100); res["mask"].append(np.mean(s_mask) * 100)
    res["drop"].append(np.mean(s_drop) * 100); res["eni"].append(np.mean(s_eni) * 100)
    print(f"   {int(sev*100):3d}%  |    {res['std'][-1]:5.1f}%   |   {res['mask'][-1]:5.1f}%  |    {res['drop'][-1]:5.1f}%   |        {res['eni'][-1]:5.1f}%")

plt.figure(figsize=(10, 6))
plt.plot(severities * 100, res["std"], 'r--o', linewidth=2, label='Standard CSP-LIF-SNN (Baseline)')
plt.plot(severities * 100, res["drop"], 'b-.^', linewidth=2, label='Channel-Dropout CSP-SNN')
plt.plot(severities * 100, res["mask"], color='orange', linestyle=':', marker='d', linewidth=2, label='Zero-Masking CSP-SNN (Variance > 2.5x)')
plt.plot(severities * 100, res["eni"], 'g-s', linewidth=2.8, label='Associative ENI-CSP-SNN (Waveform Reconstruction)')
plt.title('Session-to-Session Motor Imagery Resilience Under 50% Random Sensor Failure (PhysioNet, N=10)', fontsize=10.5)
plt.xlabel('Corrupted Sensor Severity Across 4 of 8 EEG Electrodes (%)')
plt.ylabel('Motor Imagery Classification Accuracy (%)')
plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
plt.savefig('eni_csp_final_benchmark.png', dpi=160)
print("\nDone! English benchmark plot saved: C:\\Frankenstein_ENI\\eni_csp_final_benchmark.png")
