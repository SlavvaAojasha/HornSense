"""Safe, portable HornSense model format (no executable deserialization)."""
import json
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from scipy.special import expit
from core import SR, WINDOW, STEP, N_MFCC

FORMAT = 'hornsense-logistic-regression-v1'
FEATURES = {'sample_rate': SR, 'window': WINDOW, 'step': STEP, 'n_mfcc': N_MFCC,
            'n_fft': 512, 'hop_length': 160, 'n_mels': 40, 'aggregation': 'mean_then_std'}
N = 2*N_MFCC

class PortableModel:
    classes_ = np.array([0, 1])
    n_features_in_ = N
    def __init__(self, mean, scale, coef, intercept):
        self.mean, self.scale, self.coef, self.intercept = mean, scale, coef, intercept
    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != N or not np.isfinite(X).all():
            raise ValueError('Fitur model tidak sesuai.')
        p = expit(((X-self.mean)/self.scale) @ self.coef + self.intercept)
        return np.column_stack((1-p, p))
    def predict(self, X):
        return (self.predict_proba(X)[:,1] > .5).astype(int)

def load_model(raw):
    if len(raw) > 65536: raise ValueError('Ukuran model JSON maksimal 64 KB.')
    obj = json.loads(raw)
    if not isinstance(obj,dict) or obj.get('format') != FORMAT or obj.get('features') != FEATURES or obj.get('classes') != [0,1]:
        raise ValueError('Format atau parameter model HornSense tidak sesuai.')
    arrays = [np.asarray(obj[k], dtype=float) for k in ('mean','scale','coef')]
    if any(a.shape != (N,) or not np.isfinite(a).all() or np.max(np.abs(a))>1e12 for a in arrays):
        raise ValueError('Koefisien model tidak valid.')
    if np.any(arrays[1] < 1e-12): raise ValueError('Skala model tidak valid.')
    intercept = float(obj['intercept'])
    if not np.isfinite(intercept) or abs(intercept)>1e12: raise ValueError('Intercept model tidak valid.')
    return PortableModel(*arrays, intercept)

def dump_model(model):
    if isinstance(model, PortableModel):
        mean, scale, coef, intercept = model.mean, model.scale, model.coef, model.intercept
    else:
        if not isinstance(model, Pipeline) or len(model.steps)!=2: raise ValueError('Model harus berupa pipeline StandardScaler + LogisticRegression.')
        scaler, lr = (s[1] for s in model.steps)
        if not isinstance(scaler,StandardScaler) or not isinstance(lr,LogisticRegression) or not np.array_equal(lr.classes_,[0,1]) or scaler.n_features_in_!=N or lr.coef_.shape!=(1,N) or not scaler.with_mean or not scaler.with_std:
            raise ValueError('Model bukan pipeline biner HornSense 26 fitur.')
        mean, scale, coef, intercept = scaler.mean_, scaler.scale_, lr.coef_[0], lr.intercept_[0]
    raw = json.dumps(dict(format=FORMAT,features=FEATURES,classes=[0,1],mean=mean.tolist(),scale=scale.tolist(),coef=coef.tolist(),intercept=float(intercept)),allow_nan=False,indent=2).encode()
    load_model(raw)
    return raw
