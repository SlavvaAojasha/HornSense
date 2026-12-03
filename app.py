import io
import zipfile
import soundfile as sf
import html
from datetime import datetime
from zoneinfo import ZoneInfo
from quick_train import train_online, DATASET
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import librosa
import librosa.display
import base64
from model_io import dump_model, load_model
from sklearn.metrics import confusion_matrix
from core import SR, N_MFCC, CLASSES, load_audio, features, train, metrics

st.set_page_config(page_title='HornSense', layout='wide', initial_sidebar_state='collapsed')
BASE = Path(__file__).resolve().parent
MODEL, EVAL = BASE/'model.json', BASE/'evaluasi.csv'
if 'theme_dark' not in st.session_state:
    st.session_state.theme_dark = st.session_state.get('theme_mode') == 'Dark'
# Apply the chosen palette before painting the main workspace.
def theme_css():
    css=(BASE/'style.css').read_text(encoding='utf-8')
    dark=(BASE/'dark.css').read_text(encoding='utf-8') if st.session_state.theme_dark else ''
    st.markdown('<style>'+css+dark+'</style>',unsafe_allow_html=True)
theme_css()
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans']})

for k,v in {'history':[], 'threshold':.5, 'upload_version':0, 'raw':None, 'filename':'', 'actual':'Tidak diketahui'}.items():
    if k not in st.session_state: st.session_state[k]=v
if 'model' not in st.session_state:
    try: st.session_state.model=load_model(MODEL.read_bytes()) if MODEL.exists() else None
    except Exception as e: st.session_state.model=None; st.error(f'Model tidak dapat dimuat: {e}')
if 'evaluation' not in st.session_state:
    try: st.session_state.evaluation=pd.read_csv(EVAL) if EVAL.exists() and st.session_state.model is not None else None
    except Exception as e: st.session_state.evaluation=None; st.error(f'Evaluasi tidak dapat dimuat: {e}')
ready = st.session_state.model is not None
mark=base64.b64encode((BASE/'wave-mark.png').read_bytes()).decode('ascii')
st.markdown(f'''<div class="brand-shell"><div class="brand-inner"><div class="brand-main"><div class="brand-mark"><div class="wave-icon" style="mask-image:url(data:image/png;base64,{mark});-webkit-mask-image:url(data:image/png;base64,{mark})"></div></div><div><div class="brand-name">HornSense</div><div class="brand-sub">Sistem Peringatan Bunyi Klakson pada Perangkat Embedded dengan Modalitas Suara</div></div></div><div class="brand-state"><i class="led {'ready' if ready else ''}"></i>{'MODEL SIAP' if ready else 'MODEL BELUM SIAP'}</div></div></div>''',unsafe_allow_html=True)
PAGES = ['Deteksi Audio', 'Latih Model', 'Evaluasi', 'Histori & Laporan']
if 'page' not in st.session_state or st.session_state.page not in PAGES:
    st.session_state.page = PAGES[0]

def go(page):
    st.session_state.page = page

with st.container(key='topnav'):
    nav, appearance = st.columns([4,1],vertical_alignment='center')
    with nav:
        st.segmented_control('Navigasi',PAGES,key='page',selection_mode='single',label_visibility='collapsed')
    with appearance:
        st.toggle('Dark mode', key='theme_dark', help='Aktifkan untuk tema gelap; nonaktifkan untuk tema terang.')
page = st.session_state.page or PAGES[0]

def intro(title,detail):
    st.markdown(f'<div class="page-intro"><div><h2>{html.escape(title)}</h2><p>{html.escape(detail)}</p></div></div>',unsafe_allow_html=True)

def panel(title,detail=''):
    st.markdown(f'<div class="panel-title">{html.escape(title)}<span>{html.escape(detail)}</span></div>',unsafe_allow_html=True)

def lcd(title,detail,mode='',score=None):
    meter=''
    if score is not None:
        meter=f'<div class="meter"><div class="meter-fill" style="width:{100*score:.3f}%"></div><div class="meter-threshold" style="left:{100*st.session_state.threshold:.3f}%"></div></div>'
    st.markdown(f'<div class="lcd {mode}"><div class="lcd-label">STATUS KLAKSON</div><strong>{html.escape(title)}</strong><div class="lcd-detail">{html.escape(detail)}</div>{meter}</div>',unsafe_allow_html=True)

@st.cache_data(show_spinner=False,max_entries=8)
def decode(raw):
    y,original=load_audio(io.BytesIO(raw)); X,t=features(y)
    return y,original,X,t

def get_audio():
    return decode(st.session_state.raw) if st.session_state.raw is not None else None

def feature_table(X,t,y):
    names=[f'MFCC_mean_{i+1}' for i in range(N_MFCC)]+[f'MFCC_std_{i+1}' for i in range(N_MFCC)]
    frame=pd.DataFrame(X,columns=names); frame.insert(0,'start_s',t); frame.insert(1,'end_s',np.minimum(t+1,len(y)/SR)); return frame

def figure(w=6,h=2.4):
    fig,ax=plt.subplots(figsize=(w,h),facecolor='#10273c'); ax.set_facecolor('#081827')
    ax.tick_params(colors='#b8d7e8',labelsize=8)
    for spine in ax.spines.values(): spine.set_color('#53718d')
    ax.xaxis.label.set_color('#c1dbea'); ax.yaxis.label.set_color('#c1dbea'); ax.grid(alpha=.16,color='#8cb7d4')
    return fig,ax

def show(fig):
    fig.tight_layout(pad=1.1); st.pyplot(fig,use_container_width=True); plt.close(fig)

def wave(y,w=7,h=2):
    fig,ax=figure(w,h)
    # Min/max envelope retains transient peaks in long recordings.
    stride=max(1,int(np.ceil(len(y)/12000)))
    if stride>1:
        n=(len(y)//stride)*stride
        blocks=y[:n].reshape(-1,stride); time=np.arange(0,n,stride)/SR
        ax.fill_between(time,blocks.min(axis=1),blocks.max(axis=1),color='#79d9f1',lw=0)
        if n<len(y): ax.plot(np.arange(n,len(y))/SR,y[n:],color='#79d9f1',lw=.6)
    else: ax.plot(np.arange(len(y))/SR,y,color='#79d9f1',lw=.7)
    ax.set(xlabel='Waktu (s)',ylabel='Amplitudo',xlim=(0,len(y)/SR)); show(fig)

def threshold_control():
    st.slider('Threshold peringatan',.05,.95,value=st.session_state.threshold,key='threshold_widget',step=.05,on_change=lambda:st.session_state.update(threshold=st.session_state.threshold_widget))
    st.caption('Ambang default 0,50. Geser untuk melihat perubahan hasil.')

def upload_changed():
    upload=st.session_state.get(f'upload_{st.session_state.upload_version}')
    if upload is None:
        st.session_state.raw=None; st.session_state.filename=''; st.session_state.actual='Tidak diketahui'; st.session_state['actual_input']='Tidak diketahui'; st.session_state.pop('upload_error',None); return
    raw=upload.getvalue()
    try:
        decode(raw)
        st.session_state.raw=raw; st.session_state.filename=upload.name; st.session_state.actual='Tidak diketahui'; st.session_state.pop('upload_error',None)
        st.session_state['actual_input']='Tidak diketahui'
    except Exception as e:
        st.session_state.raw=None; st.session_state.filename=''; st.session_state.upload_error=str(e)

def release_audio():
    st.session_state.raw=None; st.session_state.filename=''; st.session_state.actual='Tidak diketahui'; st.session_state.upload_version+=1
    st.session_state.pop('upload_error',None); st.session_state.pop('actual_input',None)

def upload_panel():
    panel('1. Pilih audio','WAV')
    st.file_uploader('Unggah WAV (maks. 120 detik)',type=['wav'],key=f'upload_{st.session_state.upload_version}',on_change=upload_changed)
    if st.session_state.get('upload_error'): st.error('Audio tidak valid: '+st.session_state.upload_error)
    if st.session_state.raw is not None:
        st.caption(st.session_state.filename)
        st.button('Lepas audio',on_click=release_audio,use_container_width=True)
    st.selectbox('Label aktual (opsional)',['Tidak diketahui','Klakson','Nonklakson'],index=['Tidak diketahui','Klakson','Nonklakson'].index(st.session_state.actual),key='actual_input',on_change=lambda:st.session_state.update(actual=st.session_state.actual_input))


def idle_plot(message='Belum ada audio'):
    st.markdown(f'<div class="waiting-signal">{html.escape(message)}</div>',unsafe_allow_html=True)


def audio_info(data):
    panel('Signal Properties')
    if data is None:
        rows=[('Format','WAV'),('Sampling asli','—'),('Durasi','—'),('Kanal asli','—'),('Sampling proses','16 kHz')]
    else:
        y,original,X,t=data
        info=sf.info(io.BytesIO(st.session_state.raw))
        rows=[('Format',info.format),('Sampling asli',f'{original:,} Hz'),('Durasi',f'{len(y)/SR:.2f} s'),('Kanal asli',str(info.channels)),('Sampling proses','16 kHz / Mono')]
    st.markdown('<div class="info-grid">'+''.join(f'<div><span>{html.escape(a)}</span><b>{html.escape(b)}</b></div>' for a,b in rows)+'</div>',unsafe_allow_html=True)
    if data is not None: st.markdown('<div class="valid-strip">WAV VALID</div>',unsafe_allow_html=True)
    else: st.caption('Menunggu input audio.')


def spectro(y):
    fig,ax=figure(5.8,2.35)
    s=librosa.amplitude_to_db(np.abs(librosa.stft(y,n_fft=512,hop_length=160)),ref=np.max)
    im=librosa.display.specshow(s,sr=SR,hop_length=160,x_axis='time',y_axis='linear',ax=ax,cmap='magma')
    cb=fig.colorbar(im,ax=ax,format='%+2.0f dB'); cb.ax.tick_params(colors='#b8d7e8',labelsize=7); show(fig)


def mfcc_plot(X,t):
    fig,ax=figure(5.8,2.35)
    im=ax.imshow(X[:,:N_MFCC].T,aspect='auto',origin='lower',interpolation='nearest',cmap='viridis',extent=(0,len(X),.5,N_MFCC+.5))
    ax.set(xlabel='Indeks segmen',ylabel='MFCC mean',yticks=[1,4,7,10,13]); ax.grid(False)
    cb=fig.colorbar(im,ax=ax); cb.ax.tick_params(colors='#b8d7e8',labelsize=7); show(fig)


def prediction_panel(data):
    panel('2. Hasil deteksi','MFCC / LR')
    if data is None: lcd('MENUNGGU AUDIO','Unggah WAV untuk memulai.'); return
    y,original,X,t=data
    if st.session_state.model is None: lcd('MODEL BELUM SIAP','Audio valid. Latih model untuk mendeteksi klakson.'); return
    try:
        p=st.session_state.model.predict_proba(X)[:,1]; score=float(p.max()); detected=score>=st.session_state.threshold
        lcd('KLAKSON TERDETEKSI' if detected else 'KLAKSON TIDAK TERDETEKSI',f'Skor klakson {score:.1%}  |  Threshold {st.session_state.threshold:.2f}','alert' if detected else 'clear',score)
        st.caption('Skor maksimum segmen, bukan probabilitas terkalibrasi.')
        if st.button('Simpan hasil pengujian',type='primary',use_container_width=True):
            st.session_state.history.append(dict(waktu=datetime.now(ZoneInfo("Asia/Jakarta")).strftime("%d/%m/%Y %H:%M:%S WIB"),file=st.session_state.filename,durasi_s=len(y)/SR,sampling_asli=original,label_aktual=st.session_state.actual,skor=score,threshold=st.session_state.threshold,status='Klakson' if detected else 'Nonklakson',model_source=st.session_state.get('model_source','Model unggahan / lokal'))); st.success('Hasil tersimpan.')
    except Exception as e: st.error(f'Prediksi gagal: {e}')


def report_bytes():
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('histori.csv',pd.DataFrame(st.session_state.history,columns=['waktu','file','durasi_s','sampling_asli','label_aktual','skor','threshold','status','model_source']).to_csv(index=False))
        if st.session_state.get('subset_manifest') is not None:
            z.writestr('metadata_subset.csv',st.session_state.subset_manifest.to_csv(index=False))
        ev=st.session_state.evaluation; th=st.session_state.threshold
        if ev is not None:
            pred=(ev.probability>=th).astype(int)
            z.writestr('evaluasi.csv',ev.assign(predicted=pred,threshold=th).to_csv(index=False))
            z.writestr('metrik.csv',metrics(ev,th).to_csv(index=False))
            z.writestr('confusion_matrix.csv',pd.DataFrame(confusion_matrix(ev.actual,pred,labels=[0,1]),index=['Aktual Nonklakson','Aktual Klakson'],columns=['Prediksi Nonklakson','Prediksi Klakson']).to_csv())
        data=get_audio()
        if data is not None:
            y,original,X,t=data; frame=feature_table(X,t,y)
            if st.session_state.model is not None:
                frame['probability']=st.session_state.model.predict_proba(X)[:,1]; frame['status']=np.where(frame.probability>=th,'Klakson','Nonklakson')
            z.writestr('fitur_dan_prediksi.csv',frame.to_csv(index=False))
    return out.getvalue()


if page == 'Deteksi Audio':
    intro('Deteksi klakson','Unggah rekaman WAV, dengarkan audio, dan lihat hasil deteksi secara langsung.')
    if not ready:
        with st.container(border=True,key='module_setup'):
            a,b=st.columns([3,1.15],vertical_alignment='center')
            with a:
                st.markdown('**Persiapan awal: model belum tersedia.**')
                st.write('Unggah model yang sudah dilatih atau latih model dengan UrbanSound8K. Audio tetap dapat dianalisis sebelum model siap.')
            with b:
                st.button('Siapkan / unggah model',type='primary',use_container_width=True,on_click=go,args=('Latih Model',))
    st.markdown('<div class="workflow"><b>Unggah WAV</b><span class="sep">→</span>Validasi & segmentasi<span class="sep">→</span>MFCC<span class="sep">→</span>Prediksi<span class="sep">→</span>Simpan hasil</div>',unsafe_allow_html=True)
    a,b=st.columns([1,1.25],gap='medium')
    with a:
        with st.container(border=True,key='module_input'):
            upload_panel()
            data=get_audio()
            if data is not None:
                y,original,X,t=data
                info=sf.info(io.BytesIO(st.session_state.raw))
                st.caption(f'WAV valid · {len(y)/SR:.2f} detik · {original:,} Hz · {info.channels} kanal · {len(X)} segmen')
                st.audio(st.session_state.raw,format='audio/wav')
    with b:
        with st.container(border=True,key='module_monitor'):
            threshold_control()
            prediction_panel(data)
    if data is not None:
        y,original,X,t=data
        st.markdown('### Analisis sinyal')
        with st.container(border=True,key='module_wave'):
            panel('Waveform', '16 kHz / Mono'); wave(y,11,2.5)
        with st.container(border=True,key='module_analysis'):
            tab1,tab2,tab3,tab4=st.tabs(['Spektrum FFT','Spektrogram','Fitur MFCC','Prediksi per segmen'])
            with tab1:
                fig,ax=figure(10,2.7); spec=np.abs(np.fft.rfft(y*np.hanning(len(y)))); ax.plot(np.fft.rfftfreq(len(y),1/SR),20*np.log10(np.maximum(spec,1e-8)/max(spec.max(),1e-8)),color='#79d9f1',lw=.8); ax.set(xlabel='Frekuensi (Hz)',ylabel='dB relatif'); show(fig)
            with tab2: spectro(y)
            with tab3:
                mfcc_plot(X,t); frame=feature_table(X,t,y); st.dataframe(frame,hide_index=True,height=250,use_container_width=True); st.download_button('Unduh fitur CSV',frame.to_csv(index=False),'fitur.csv','text/csv')
            with tab4:
                if not ready: st.info('Latih model untuk melihat prediksi per segmen.')
                else:
                    p=st.session_state.model.predict_proba(X)[:,1]; th=st.session_state.threshold
                    fig,ax=figure(10,2.6); ax.plot(t,p,marker='.',color='#79d9f1'); ax.axhline(th,color='#ffb191',ls='--',label='Threshold'); ax.set(xlabel='Awal segmen (s)',ylabel='Skor klakson',ylim=(0,1)); ax.legend(facecolor='#18354c',labelcolor='#c1dbea'); show(fig)
                    frame=feature_table(X,t,y); frame['probability']=p; frame['status']=np.where(p>=th,'Klakson','Nonklakson'); st.dataframe(frame[['start_s','end_s','probability','status']],hide_index=True,use_container_width=True); st.download_button('Unduh prediksi CSV',frame.to_csv(index=False),'prediksi.csv','text/csv')
    else:
        with st.container(border=True,key='module_wave'):
            panel('Waveform & analisis sinyal'); idle_plot('Unggah WAV untuk menampilkan waveform, FFT, spektrogram dan MFCC.')
    with st.expander('Tentang metode dan parameter sistem'):
        st.markdown('**MFCC + Logistic Regression + threshold.** Audio mono 16 kHz, segmen 1 detik, overlap 50%, 13 koefisien MFCC dengan mean dan standar deviasi (26 fitur). StandardScaler diterapkan sebelum Logistic Regression. Skor klip adalah maksimum skor segmen. Label segmen diwariskan dari klip. Prototipe indikatif berbasis web, bukan firmware atau sertifikasi alat keselamatan.')
elif page == 'Latih Model':
    intro('Persiapkan model','Unggah model yang sudah dilatih, atau latih model baru dari dataset UrbanSound8K.')
    if st.session_state.pop('trained_notice',False): st.success('Model berhasil dilatih dan aktif untuk sesi ini. Unduh model dan evaluasi di bagian bawah halaman.')
    if ready:
        with st.container(border=True,key='module_ready'):
            a,b=st.columns([2,1])
            with a: st.success('Model siap digunakan. Pelatihan ulang bersifat opsional.')
            with b: st.button('Mulai deteksi audio',type='primary',use_container_width=True,on_click=go,args=('Deteksi Audio',))
    with st.container(border=True,key='module_online'):
        panel('Latih otomatis dari UrbanSound8K','ONLINE')
        st.write('Unduh subset suara nyata dan latih model langsung di website. Tidak perlu VS Code atau mengunduh dataset lengkap.')
        a,b,c=st.columns(3)
        a.markdown('**90 klip audio**  \n30 klakson, 60 nonklakson')
        b.markdown('**7 kelas sumber**  \nKlasifikasi biner')
        c.markdown('**10 fold asli**  \nEvaluasi out-of-fold')
        st.caption('Subset tetap dipilih dari metadata UrbanSound8K; bukan dataset lengkap. Unduhan dilakukan oleh server dan membutuhkan akses ke mirror Hugging Face.')
        if st.button('Download dataset & latih model',type='primary',use_container_width=True,key='online_train'):
            bar=st.progress(0,text='Menyiapkan pelatihan...')
            try:
                model,ev,manifest=train_online(lambda p,t:bar.progress(min(float(p),1.),text=t))
                st.session_state.model=model
                st.session_state.evaluation=ev
                st.session_state.subset_manifest=manifest
                st.session_state.model_source=DATASET
                st.session_state.threshold=.5
                st.session_state.pop('threshold_widget',None)
                st.session_state.trained_notice=True
                st.rerun()
            except Exception as e:
                st.error(f'Pelatihan online gagal: {e}. Coba lagi atau gunakan unggahan model JSON. Model sebelumnya tidak diubah.')
        if st.session_state.get('subset_manifest') is not None:
            st.success('Model subset UrbanSound8K aktif. Buka Evaluasi untuk melihat hasil aktual.')
            st.download_button('Unduh metadata subset CSV',st.session_state.subset_manifest.to_csv(index=False),'metadata_subset.csv','text/csv',use_container_width=True)
    with st.container(border=True,key='module_import'):
        panel('Unggah model siap pakai','JSON')
        st.write('Tidak perlu memasukkan file ke repository. Pilih model.json hasil pelatihan HornSense; evaluasi.csv bersifat opsional.')
        a,b=st.columns(2)
        with a: incoming=st.file_uploader('File model',type=['json'],key='model_upload')
        with b: incoming_ev=st.file_uploader('File evaluasi (opsional)',type=['csv'],key='eval_upload')
        if st.button('Gunakan model ini',type='primary',disabled=incoming is None,use_container_width=True):
            try:
                imported=load_model(incoming.getvalue())
                ev=None
                if incoming_ev is not None:
                    ev=pd.read_csv(io.BytesIO(incoming_ev.getvalue()))
                    if not {'fold','actual','probability'}.issubset(ev.columns) or ev.empty: raise ValueError('CSV evaluasi tidak memiliki kolom yang diperlukan.')
                    for k in ('fold','actual','probability'): ev[k]=pd.to_numeric(ev[k],errors='raise')
                    if not ev.fold.isin(range(1,11)).all() or not ev.actual.isin([0,1]).all() or not ev.probability.between(0,1).all(): raise ValueError('Nilai CSV evaluasi tidak valid.')
                st.session_state.model=imported; st.session_state.evaluation=ev; st.session_state.subset_manifest=None; st.session_state.model_source="Model unggahan: "+incoming.name
                st.session_state.import_notice=True; st.rerun()
            except Exception as e: st.error(f'File tidak dapat digunakan: {e}')
        if st.session_state.pop('import_notice',False): st.success('Model berhasil dimuat. Buka Deteksi Audio untuk menggunakannya.')
        st.caption('Model yang diunggah berlaku untuk sesi browser ini. Pastikan CSV evaluasi berasal dari model yang sama.')
        with st.expander('Punya model.joblib dari versi sebelumnya?'):
            st.write('Konversikan model lama yang kamu buat sendiri di komputer lokal. File joblib tidak dimuat dari unggahan publik karena dapat menjalankan kode Python.')
            st.code('python convert_model.py model.joblib model.json',language='bash')
            st.write('Setelah itu, unggah model.json di atas.')
    st.markdown('### Pelatihan dari folder lokal (opsional)')
    a,b=st.columns([1.4,1],gap='medium')
    with a:
        with st.container(border=True,key='module_training'):
            panel('1. Download dataset','UrbanSound8K')
            st.write('Unduh dan ekstrak dataset resmi yang berisi suara klakson dan suara lingkungan lainnya.')
            st.link_button('Buka UrbanSound8K','https://urbansounddataset.weebly.com/urbansound8k.html',use_container_width=True)
            panel('2. Pilih folder dataset')
            if 'dataset_root' not in st.session_state: st.session_state.dataset_root=str(BASE/'UrbanSound8K')
            root=st.text_input('Lokasi folder UrbanSound8K',value=st.session_state.dataset_root,key='dataset_input',on_change=lambda:st.session_state.update(dataset_root=st.session_state.dataset_input))
            st.caption('Masukkan path folder hasil ekstrak, bukan path ZIP atau file CSV.')
            path=Path(root.strip().strip(chr(34))).expanduser()
            valid=(path/'metadata'/'UrbanSound8K.csv').is_file() and all((path/'audio'/f'fold{i}').is_dir() for i in range(1,11))
            if valid: st.success('Struktur folder dataset ditemukan.')
            else: st.info('Folder dataset belum ditemukan. Cek lokasi dan struktur pada panduan di sebelah kanan.')
            panel('3. Latih dan uji model','10 fold')
            if st.button('Mulai pelatihan',type='primary',use_container_width=True,disabled=not valid):
                bar=st.progress(0,text='Memulai ekstraksi fitur')
                try:
                    model,ev=train(path,lambda p,t:bar.progress(min(p,1.),text=t)); MODEL.write_bytes(dump_model(model)); ev.to_csv(EVAL,index=False); st.session_state.model=model; st.session_state.evaluation=ev; st.session_state.subset_manifest=None; st.session_state.model_source="Dataset folder lokal"; st.session_state.trained_notice=True; st.rerun()
                except Exception as e: st.error(f'Pelatihan gagal: {e}')
    with b:
        with st.container(border=True,key='module_guide'):
            panel('Struktur folder dataset')
            st.code('UrbanSound8K/\n  audio/\n    fold1/\n    fold2/\n    ...\n    fold10/\n  metadata/\n    UrbanSound8K.csv',language=None)
            st.caption('Jika memakai Streamlit Cloud, path laptop tidak dapat diakses server. Latih secara lokal, lalu unggah model.json dan evaluasi.csv melalui formulir di atas.')
            panel('Kelas yang digunakan','7 kelas')
            st.dataframe(pd.DataFrame([{'Kelas':v,'Label':'Klakson' if k==1 else 'Nonklakson'} for k,v in CLASSES.items()]),hide_index=True,use_container_width=True)
    if ready:
        with st.container(border=True,key='module_model_export'):
            panel('File model dan evaluasi')
            a,b=st.columns(2)
            a.download_button('Unduh model.json',dump_model(st.session_state.model),'model.json','application/json',use_container_width=True)
            if st.session_state.evaluation is not None: b.download_button('Unduh evaluasi.csv',st.session_state.evaluation.to_csv(index=False),'evaluasi.csv','text/csv',use_container_width=True)
elif page=='Evaluasi':
    intro('Evaluasi model','Confusion matrix dan metrik dari pengujian out-of-fold pada level klip.')
    ev=st.session_state.evaluation
    if ev is None:
        st.info('Belum ada hasil evaluasi. Latih model terlebih dahulu.')
        st.button('Latih model',type='primary',on_click=go,args=('Latih Model',))
    else:
        st.caption(f'{len(ev)} klip evaluasi · {ev.fold.nunique()} fold · '+str(ev.dataset.iloc[0] if 'dataset' in ev and ev.dataset.nunique()==1 else st.session_state.get('model_source','Model unggahan / lokal')))
        threshold_control(); threshold=st.session_state.threshold; m=metrics(ev,threshold); pred=(ev.probability>=threshold).astype(int)
        for col,k in zip(st.columns(4),['accuracy','precision','recall','f1']): col.metric(k.upper(),f'{m[k].mean():.1%}',f'SD {m[k].std(ddof=0):.1%}',delta_color='off')
        a,b=st.columns([1,1.3]); cm=confusion_matrix(ev.actual,pred,labels=[0,1])
        with a:
            with st.container(border=True,key='module_cm'):
                panel('Confusion matrix'); fig,ax=figure(4,3.2); ax.imshow(cm,cmap='Blues'); ax.grid(False)
                for i in range(2):
                    for j in range(2): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else '#102338')
                ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Nonklakson','Klakson'],yticklabels=['Nonklakson','Klakson'],xlabel='Prediksi',ylabel='Aktual'); show(fig)
        with b:
            with st.container(border=True,key='module_metrics'):
                panel('Metrik per fold'); st.dataframe(m,height=280,hide_index=True,use_container_width=True); st.download_button('Ekspor metrik CSV',m.to_csv(index=False),'metrik.csv','text/csv'); st.download_button('Ekspor evaluasi CSV',ev.assign(predicted=pred,threshold=threshold).to_csv(index=False),'evaluasi.csv','text/csv')
        st.caption('Metrik merupakan rata-rata per fold. Threshold selain 0,5 bersifat eksploratif, bukan optimasi pada data uji.')
elif page == 'Histori & Laporan':
    intro('Histori & laporan','Lihat hasil pengujian yang tersimpan dan unduh data untuk dokumentasi.')
    with st.container(border=True,key='module_history'):
        panel('Histori pengujian',f'{len(st.session_state.history)} hasil')
        if st.session_state.history:
            hist=pd.DataFrame(st.session_state.history); st.dataframe(hist.iloc[::-1],height=300,hide_index=True,use_container_width=True)
            a,b=st.columns(2)
            a.download_button('Unduh histori CSV',hist.to_csv(index=False),'histori.csv','text/csv',use_container_width=True)
            if b.button('Hapus histori sesi',use_container_width=True): st.session_state.history=[]; st.rerun()
        else:
            st.info('Belum ada histori. Unggah WAV dan klik Simpan hasil pengujian setelah prediksi muncul.')
            st.button('Buka deteksi audio',on_click=go,args=('Deteksi Audio',))
        st.caption('Histori disimpan selama sesi browser aktif. Unduh CSV untuk arsip permanen.')
    with st.container(border=True,key='module_reports'):
        panel('Ekspor laporan','ZIP / CSV')
        st.write('Paket berisi histori, fitur dan prediksi audio aktif, serta metrik evaluasi dan confusion matrix jika tersedia.')
        st.download_button('Unduh laporan lengkap',report_bytes(),'HornSense_Report.zip','application/zip',type='primary',disabled=not (st.session_state.raw is not None or st.session_state.history or st.session_state.evaluation is not None))
