from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib

SR=16000
WINDOW=16000
STEP=8000
N_MFCC=13
CLASSES={0:'air_conditioner',1:'car_horn',3:'dog_bark',5:'engine_idling',7:'jackhammer',8:'siren',9:'street_music'}

def load_audio(source):
    with sf.SoundFile(source) as f:
        if f.format not in ('WAV','WAVEX','RF64'): raise ValueError('Format harus WAV.')
        if not 8000 <= f.samplerate <= 192000: raise ValueError('Sampling rate di luar 8–192 kHz.')
        if not 0 < len(f)/f.samplerate <= 120: raise ValueError('Durasi harus 0–120 detik.')
        original=f.samplerate
        y=f.read(dtype='float32',always_2d=True).mean(axis=1)
    if not np.isfinite(y).all(): raise ValueError('Audio mengandung nilai tidak valid.')
    y=librosa.resample(y,orig_sr=original,target_sr=SR) if original!=SR else y
    if not len(y): raise ValueError('Audio kosong.')
    return y,original

def features(y):
    starts=list(range(0,max(1,len(y)-WINDOW+1),STEP))
    if starts[-1]+WINDOW<len(y): starts.append(starts[-1]+STEP)
    rows=[]
    for start in starts:
        segment=y[start:start+WINDOW]
        segment=np.pad(segment,(0,WINDOW-len(segment)))
        m=librosa.feature.mfcc(y=segment,sr=SR,n_mfcc=N_MFCC,n_fft=512,hop_length=160,n_mels=40)
        rows.append(np.r_[m.mean(axis=1),m.std(axis=1)])
    return np.asarray(rows),np.asarray(starts)/SR

def new_model():
    return make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42))

def clip_scores(model, X, ids):
    p=model.predict_proba(X)[:,1]
    return pd.Series(p,index=ids).groupby(level=0).max()

def train(root,progress=lambda *args:None):
    root=Path(root)
    meta=pd.read_csv(root/'metadata'/'UrbanSound8K.csv')
    required={'slice_file_name','fold','classID','class'}
    if not required.issubset(meta.columns): raise ValueError('Kolom metadata tidak lengkap.')
    meta=meta[meta.classID.isin(CLASSES)].reset_index(drop=True)
    if set(meta.classID)!=set(CLASSES) or not (meta.classID.map(CLASSES)==meta['class']).all(): raise ValueError('Kelas dataset tidak sesuai.')
    if set(meta.fold)!=set(range(1,11)): raise ValueError('Dataset harus memiliki 10 fold resmi.')
    X=[]; ids=[]; labels=[]; folds=[]
    for i,r in meta.iterrows():
        y,_=load_audio(root/'audio'/f'fold{r.fold}'/r.slice_file_name)
        a,_=features(y); X.extend(a); ids.extend([i]*len(a)); labels.extend([int(r.classID==1)]*len(a)); folds.extend([r.fold]*len(a))
        if i%25==0: progress(.8*(i+1)/len(meta),f'Ekstraksi {i+1}/{len(meta)}')
    X=np.asarray(X); ids=np.asarray(ids); labels=np.asarray(labels); folds=np.asarray(folds)
    results=[]
    for f in range(1,11):
        mask=folds==f
        model=new_model().fit(X[~mask],labels[~mask])
        scores=clip_scores(model,X[mask],ids[mask])
        for i,p in scores.items(): results.append(dict(file=meta.loc[i,'slice_file_name'],fold=f,actual=int(meta.loc[i,'classID']==1),probability=float(p)))
        progress(.8+.02*f,f'Evaluasi fold {f}/10')
    model=new_model().fit(X,labels)
    return model,pd.DataFrame(results)

def metrics(df,threshold):
    rows=[]
    for fold,g in df.groupby('fold'):
        y=g.actual; p=(g.probability>=threshold).astype(int)
        rows.append(dict(fold=fold,accuracy=accuracy_score(y,p),precision=precision_score(y,p,zero_division=0),recall=recall_score(y,p,zero_division=0),f1=f1_score(y,p,zero_division=0)))
    return pd.DataFrame(rows)
