"""Bounded, session-local download and training for HornSense."""
import io
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import quote
import pandas as pd
import soundfile as sf
from core import CLASSES, train
from model_io import dump_model, load_model

META = 'https://huggingface.co/datasets/danavery/urbansound8K/resolve/main/UrbanSound8K.csv'
AUDIO = 'https://huggingface.co/datasets/MahiA/UrbanSound8K/resolve/main/audios/'
DATASET = 'UrbanSound8K subset (90 clips; 10 original folds)'


def fetch(url, limit=8*1024*1024):
    for attempt in range(2):
        try:
            with urlopen(Request(url, headers={'User-Agent':'HornSense/1.0'}), timeout=20) as response:
                data = response.read(limit+1)
                if len(data)>limit:
                    raise ValueError('File melebihi batas unduhan.')
                return data
        except Exception:
            if attempt == 1:
                raise


def get_clip(root, row):
    name = str(row['slice_file_name'])
    if not re.fullmatch(r'\d+-\d+-\d+-\d+\.wav', name):
        raise ValueError('Nama WAV pada metadata tidak valid.')
    fold = int(row['fold'])
    url = AUDIO + f'fold{fold}/' + quote(name)
    raw = fetch(url)
    info = sf.info(io.BytesIO(raw))
    if info.format not in ('WAV','WAVEX','RF64') or not 8000 <= info.samplerate <= 192000 or not 0 < info.duration <= 4.1:
        raise ValueError(f'Audio tidak valid: {name}')
    # Confirm duration is consistent with the original clip metadata (rounding tolerance).
    if abs(info.duration - (float(row['end'])-float(row['start']))) > .15:
        raise ValueError(f'Durasi audio berbeda dari metadata: {name}')
    dest=root/'audio'/f'fold{fold}'/name
    dest.write_bytes(raw)
    return name


def select_subset(meta):
    required={'slice_file_name','fsID','start','end','fold','classID','class'}
    if not required.issubset(meta.columns):
        raise ValueError('Metadata UrbanSound8K tidak lengkap.')
    meta=meta[meta.classID.isin(CLASSES)].copy()
    if not (meta.classID.map(CLASSES)==meta['class']).all():
        raise ValueError('Label metadata tidak sesuai.')
    if meta.groupby('fsID').fold.nunique().max()>1:
        raise ValueError('Sumber rekaman muncul pada beberapa fold.')
    selected=[]
    for fold in range(1,11):
        for cid in CLASSES:
            count=3 if cid==1 else 1
            g=meta[(meta.fold==fold)&(meta.classID==cid)].sample(frac=1,random_state=42+fold*10+cid)
            first=g.drop_duplicates('fsID')
            g=pd.concat([first,g.loc[~g.index.isin(first.index)]]).drop_duplicates('slice_file_name')
            if len(g)<count:
                raise ValueError(f'Fold {fold}, kelas {cid}: jumlah klip tidak mencukupi.')
            selected.append(g.iloc[:count])
    return pd.concat(selected).sort_values(['fold','classID','slice_file_name']).reset_index(drop=True)


def train_online(progress=lambda p,t:None):
    """Return portable model, out-of-fold CSV data, and the exact sample manifest."""
    progress(0.01,'Mengunduh metadata UrbanSound8K...')
    subset=select_subset(pd.read_csv(io.BytesIO(fetch(META))))
    with tempfile.TemporaryDirectory(prefix='hornsense_') as tmp:
        root=Path(tmp)
        (root/'metadata').mkdir()
        for fold in range(1,11): (root/'audio'/f'fold{fold}').mkdir(parents=True)
        subset.to_csv(root/'metadata'/'UrbanSound8K.csv',index=False)
        # Fixed selection, not chosen based on prediction results. Fail explicitly if unavailable.
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures=[pool.submit(get_clip,root,row) for row in subset.to_dict('records')]
            try:
                for n,f in enumerate(as_completed(futures),1):
                    f.result()
                    progress(.05+.45*n/len(futures),f'Mengunduh WAV: {n}/{len(futures)}')
            except Exception:
                for f in futures: f.cancel()
                raise
        progress(.50,'Ekstraksi MFCC...')
        model,ev=train(root,lambda p,t:progress(.50+.49*p,t))
        if len(ev)!=len(subset) or ev.file.nunique()!=len(subset):
            raise ValueError('Jumlah hasil evaluasi tidak sesuai dengan subset.')
        ev=ev.merge(subset[['slice_file_name','fsID','class']].rename(columns={'slice_file_name':'file','class':'source_class'}),on='file',validate='one_to_one')
        ev['dataset']=DATASET
        subset['audio_url']=[AUDIO+f'fold{f}/'+quote(n) for f,n in zip(subset.fold,subset.slice_file_name)]
        subset['metadata_url']=META
        portable=load_model(dump_model(model))
    progress(1.,'Pelatihan dan evaluasi selesai.')
    return portable,ev,subset

if __name__=='__main__':
    model,ev,subset=train_online(lambda p,t:print(f'{p:.0%} {t}',flush=True))
    out=Path('hasil_subset'); out.mkdir(exist_ok=True)
    (out/'model.json').write_bytes(dump_model(model))
    ev.to_csv(out/'evaluasi.csv',index=False)
    subset.to_csv(out/'metadata_subset.csv',index=False)
