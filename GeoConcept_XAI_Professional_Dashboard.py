from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
import rasterio
import streamlit as st
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

# Save as C:\GeoConcept-XAI\app.py and run: streamlit run app.py
ROOT = Path(__file__).resolve().parent
for p in (ROOT / 'src', ROOT / 'src' / 'models', ROOT / 'src' / 'data'):
    # Use a normal conditional: Streamlit magic otherwise renders None for each path.
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

CHECKPOINT = ROOT / 'outputs/checkpoints/geo_fusion_full_best.pth'
SPLIT_CSV = ROOT / 'outputs/dataset_split.csv'
STATS = ROOT / 'outputs/spectral_statistics.npz'
REPORTS = ROOT / 'outputs/reports'
PLOTS = ROOT / 'outputs/plots'
XAI = ROOT / 'outputs/xai'
XAI100 = ROOT / 'outputs/xai_100'
XAI100_PLOTS = XAI100 / 'plots'
XAI100_REPORTS = XAI100 / 'reports'
SPATIAL_SAMPLES = XAI100 / 'spatial_importance_samples'
DEVICE = torch.device('cpu')
BANDS = ['B01','B02','B03','B04','B05','B06','B07','B08','B8A','B09','B10','B11','B12']
DEFAULT_CLASSES = ['AnnualCrop','Forest','HerbaceousVegetation','Highway','Industrial','Pasture','PermanentCrop','Residential','River','SeaLake']
torch.set_num_threads(4)

st.set_page_config(page_title='GeoConcept-XAI', page_icon='🛰️', layout='wide', initial_sidebar_state='expanded')
st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root{--bg:#07090d;--sidebar:#0b0f15;--panel:#111a25;--border:#29394b;--text:#edf3fa;--muted:#9aabbe;--accent:#56c7f5}
html,body,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:var(--bg);color:var(--text);font-family:'DM Sans',sans-serif}
[data-testid="stHeader"]{background:rgba(7,9,13,.96)}
[data-testid="stSidebar"]{background:var(--sidebar);border-right:1px solid #202b38}
[data-testid="stSidebar"]>div:first-child{padding-top:1.2rem}
[data-testid="stSidebar"] h2{font-family:'Space Grotesk',sans-serif;font-size:1.25rem}
[data-testid="stSidebar"] [data-testid="stRadio"] label{padding:7px 10px;border-radius:8px}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{background:#172231}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,[data-testid="stSidebar"] [data-testid="stCaptionContainer"]{color:#9eacbd}
h1,h2,h3,h4{color:var(--text)!important;font-family:'Space Grotesk',sans-serif!important;letter-spacing:-.025em}
h1{font-size:2.05rem!important}h2{font-size:1.55rem!important}h3{font-size:1.15rem!important}
p,li{color:#c4cfdb}
.hero{position:relative;overflow:hidden;padding:30px 34px;margin:4px 0 28px;border:1px solid #29445b;border-radius:18px;background:radial-gradient(circle at 88% 20%,rgba(38,157,210,.18),transparent 34%),linear-gradient(115deg,#111b29 0%,#0e1722 58%,#102331 100%);box-shadow:0 14px 36px rgba(0,0,0,.22)}
.hero:after{content:'';position:absolute;width:230px;height:230px;right:-75px;bottom:-145px;border:1px solid rgba(125,211,252,.18);border-radius:50%;box-shadow:0 0 0 28px rgba(125,211,252,.025),0 0 0 58px rgba(125,211,252,.02)}
.kicker{color:#8be0ff;font-size:10px;font-weight:700;letter-spacing:2.2px;text-transform:uppercase}
.hero h1{font-size:2.35rem!important;margin:10px 0 7px!important}.hero p{color:#aebdce;margin:0;font-size:1rem;max-width:760px}
.section{color:var(--accent);font-size:10px;font-weight:700;letter-spacing:1.8px;margin:0 0 6px;text-transform:uppercase}
.metric{background:linear-gradient(145deg,#131e2b,#0e151f);border:1px solid #27384a;border-radius:14px;padding:17px 18px;min-height:112px;box-shadow:0 8px 22px rgba(0,0,0,.13)}
.metric .label{color:#9eafc2;font-size:10px;font-weight:700;letter-spacing:1px;text-transform:uppercase}.metric .value{color:#f4f8fc;font-family:'Space Grotesk',sans-serif;font-size:27px;font-weight:700;margin-top:9px;line-height:1.2}.metric .note{color:#8092a7;font-size:11px;margin-top:7px}
[data-testid="stDataFrame"],[data-testid="stTable"]{border:1px solid var(--border);border-radius:10px;overflow:hidden}
[data-testid="stExpander"]{border:1px solid var(--border);border-radius:10px;background:#0e151e}
[data-testid="stFileUploader"]{border:1px dashed #38516a;border-radius:12px;background:#0e151e}
[data-testid="stSelectbox"]>div>div,[data-testid="stTextInput"] input{background:#111a25;border-color:#314256;color:var(--text)}
[data-testid="stAlert"]{border-radius:10px}
.stButton>button,.stDownloadButton>button{background:linear-gradient(100deg,#39aee2,#62d0f3);color:#07111a;border:0;border-radius:9px;font-weight:700;min-height:42px}
.stButton>button:hover,.stDownloadButton>button:hover{background:#8be0ff;color:#07111a;border:0}
hr{border-color:#263444}#MainMenu,footer,.stDeployButton{visibility:hidden}[data-testid="stToolbar"]{background:transparent}
</style>''', unsafe_allow_html=True)


def metric(label, value, note=''):
    st.markdown(f'<div class="metric"><div class="label">{label}</div><div class="value">{value}</div><div class="note">{note}</div></div>', unsafe_allow_html=True)


def read_json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
    except Exception as e:
        st.warning(f'Unable to read {path.name}: {e}')
        return None


def read_csv(path):
    try:
        return pd.read_csv(path) if path and path.exists() else None
    except Exception as e:
        st.warning(f'Unable to read {path.name}: {e}')
        return None


def first_existing(*paths):
    return next((p for p in paths if p.exists()), None)


def show_plot(path, caption=None):
    if path.exists():
        st.image(str(path), caption=caption, width='stretch')
    else:
        st.info(f'Plot not found: {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}')


def download(path, label=None):
    if path and path.exists() and path.is_file():
        st.download_button(label or f'Download {path.name}', path.read_bytes(), file_name=path.name, key=f'dl_{path.as_posix()}')


def class_names():
    if SPLIT_CSV.exists():
        try:
            d = pd.read_csv(SPLIT_CSV)
            if {'label','class_name'}.issubset(d.columns):
                m = d[['label','class_name']].drop_duplicates().sort_values('label')
                names = m.class_name.astype(str).tolist()
                if len(names) == 10: return names
        except Exception: pass
    return DEFAULT_CLASSES

CLASSES = class_names()

@st.cache_resource(show_spinner='Loading trained GeoConcept-XAI model...')
def load_model():
    if not CHECKPOINT.exists(): raise FileNotFoundError(f'Checkpoint not found: {CHECKPOINT}')
    from geo_fusion import CrossAttentionFusion
    model = CrossAttentionFusion(num_classes=10, fusion_dim=256, num_heads=4).to(DEVICE)
    ckpt = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=False)
    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt: state = ckpt['model_state_dict']
    elif isinstance(ckpt, dict) and 'state_dict' in ckpt: state = ckpt['state_dict']
    else: state = ckpt
    model.load_state_dict(state)
    model.eval()
    return model

@st.cache_data
def load_stats():
    if not STATS.exists(): raise FileNotFoundError(f'Normalization statistics not found: {STATS}')
    z = np.load(STATS)
    mean, std = z['mean'].astype(np.float32), z['std'].astype(np.float32)
    std = np.where(std == 0, 1.0, std)
    return mean, std


def logits_of(model, x):
    out = model(x)
    return out[0] if isinstance(out, (tuple,list)) else out


def normalize(raw):
    if raw.shape != (13,64,64): raise ValueError(f'Expected 13x64x64 GeoTIFF; received {raw.shape}')
    mean,std = load_stats()
    raw = np.nan_to_num(raw.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    arr = (raw - mean[:,None,None]) / std[:,None,None]
    return torch.from_numpy(np.ascontiguousarray(arr)).float().unsqueeze(0)


def rgb_preview(x):
    a = x[0].cpu().numpy()[[3,2,1]].transpose(1,2,0)
    out = np.zeros_like(a)
    for c in range(3):
        lo,hi = np.percentile(a[:,:,c],[2,98])
        out[:,:,c] = np.clip((a[:,:,c]-lo)/(hi-lo+1e-8),0,1)
    return out


def predict(model,x):
    with torch.no_grad():
        probs = torch.softmax(logits_of(model,x),dim=1)[0]
    idx = int(probs.argmax().item())
    return idx,float(probs[idx].item()),probs.cpu().numpy()


def occlusion_xai(model,x,patch=8):
    with torch.no_grad():
        base = torch.softmax(logits_of(model,x),dim=1)[0]
        cls = int(base.argmax().item()); conf = float(base[cls].item())
        band = []
        for b in range(13):
            z=x.clone(); z[:,b]=0
            band.append(conf-float(torch.softmax(logits_of(model,z),dim=1)[0,cls].item()))
        spatial=np.zeros((8,8),np.float32)
        for r in range(8):
            for c in range(8):
                z=x.clone(); z[:,:,r*patch:(r+1)*patch,c*patch:(c+1)*patch]=0
                p=float(torch.softmax(logits_of(model,z),dim=1)[0,cls].item())
                spatial[r,c]=conf-p
    heat=F.interpolate(torch.tensor(spatial)[None,None],size=(64,64),mode='bilinear',align_corners=False)[0,0].numpy()
    return np.asarray(band),heat,cls,conf

metrics = read_json(REPORTS/'evaluation_metrics.json')
summary100 = read_json(first_existing(XAI100_REPORTS/'summary_100_images.json', XAI100/'summary_100_images.json') or (XAI100_REPORTS/'summary_100_images.json'))

with st.sidebar:
    st.markdown('## 🛰️ GeoConcept-XAI')
    st.caption('MULTISPECTRAL INTELLIGENCE PLATFORM')
    st.markdown('---')
    st.markdown('**WORKSPACE**')
    page = st.radio('NAVIGATION', ['Overview','Image Prediction','Model Evaluation','Spectral Analysis','Spatial Explainability','100-Image Experiment','Reports & Downloads','About Model'], label_visibility='collapsed')
    st.markdown('---')
    st.markdown('**SYSTEM HEALTH**')
    status_items = [('Trained checkpoint', CHECKPOINT.exists()), ('Evaluation outputs', (REPORTS / 'evaluation_metrics.json').exists()), ('100-image XAI outputs', XAI100_PLOTS.exists())]
    for label, available in status_items:
        dot = '🟢' if available else '⚪'
        status = 'Ready' if available else 'Not found'
        st.markdown(f'<div style="display:flex;justify-content:space-between;gap:8px;padding:5px 0;color:#aebdce;font-size:12px"><span>{label}</span><span>{dot} {status}</span></div>', unsafe_allow_html=True)
    st.markdown('---')
    st.caption('EuroSAT · 13 spectral bands · 10 land-cover classes')

st.markdown('''<div class="hero">
  <div class="kicker">EUROSAT MULTISPECTRAL · SPECTRAL–SPATIAL FUSION · EXPLAINABLE AI</div>
  <h1>GeoConcept-XAI</h1>
  <p>An explainable satellite intelligence system for land-cover classification, model evaluation and spectral–spatial interpretation.</p>
</div>''', unsafe_allow_html=True)

if page=='Overview':
    st.markdown('<div class="section">PROJECT OVERVIEW</div>',unsafe_allow_html=True); st.subheader('Model performance at a glance')
    vals=[('Test accuracy',metrics.get('accuracy') if metrics else None),('Macro precision',metrics.get('precision_macro') if metrics else None),('Macro recall',metrics.get('recall_macro') if metrics else None),('Macro F1-score',metrics.get('f1_macro') if metrics else None)]
    cols=st.columns(4)
    for col,(label,v) in zip(cols,vals):
        with col: metric(label, f'{float(v)*100:.2f}%' if v is not None else '—', 'Held-out test set')
    st.write(''); left,right=st.columns([1.1,.9])
    with left:
        st.markdown('### Evaluation summary')
        st.markdown(f'''<div class="metric"><b>Dataset:</b> EuroSAT Multispectral<br><br><b>Input:</b> 13 bands × 64 × 64<br><br><b>Test samples:</b> {metrics.get('test_samples',4050) if metrics else 4050:,}<br><br><b>Model:</b> Cross-Attention Fusion<br><br><b>Device:</b> CPU</div>''',unsafe_allow_html=True)
    with right:
        st.markdown('### 100-image XAI experiment')
        if summary100:
            metric('Selected-image accuracy',f"{summary100.get('accuracy_on_selected_images',0):.2f}%",'100 selected test images')
            st.write(''); metric('Average confidence',f"{summary100.get('average_prediction_confidence',0):.2f}%",'Mean softmax confidence')
        else: st.info('100-image summary JSON not found.')
    st.markdown('### Test-set confusion matrix'); show_plot(PLOTS/'confusion_matrix.png')
    st.caption('Test-set evaluation and the 100-image XAI experiment are separate experiments.')

elif page=='Image Prediction':
    st.markdown('<div class="section">LIVE MODEL INFERENCE</div>',unsafe_allow_html=True); st.subheader('Upload a multispectral satellite image')
    st.write('Upload a GeoTIFF containing exactly 13 bands with dimensions 64 × 64 pixels.')
    upload=st.file_uploader('Choose a 13-band GeoTIFF',type=['tif','tiff'])
    if upload:
        try:
            with rasterio.MemoryFile(upload.getvalue()) as mem:
                with mem.open() as src:
                    raw=src.read().astype(np.float32); meta={'bands':src.count,'width':src.width,'height':src.height,'crs':str(src.crs) if src.crs else 'Not provided'}
            x=normalize(raw).to(DEVICE)
            a,b=st.columns(2)
            with a: st.markdown('### Satellite image preview'); st.image(rgb_preview(x),caption='Natural-colour composite (B04, B03, B02)',width='stretch')
            with b: st.markdown('### Input metadata'); st.json(meta)
            if st.button('Run land-cover prediction',use_container_width=True):
                model=load_model(); idx,conf,probs=predict(model,x)
                st.session_state['prediction']={'idx':idx,'conf':conf,'probs':probs,'tensor':x.cpu(),'filename':upload.name}
            result=st.session_state.get('prediction')
            if result and result['filename']==upload.name:
                st.divider(); st.markdown('### Prediction result'); c1,c2=st.columns(2)
                with c1: metric('Predicted class',CLASSES[result['idx']],'Model output')
                with c2: metric('Prediction confidence',f"{result['conf']*100:.2f}%",'Softmax probability')
                df=pd.DataFrame({'Land-cover class':CLASSES,'Probability':result['probs']}).sort_values('Probability',ascending=False)
                st.markdown('### Class probabilities'); st.bar_chart(df.set_index('Land-cover class'),y='Probability',horizontal=True)
                st.dataframe(df.style.format({'Probability':'{:.4f}'}),use_container_width=True,hide_index=True)
                if st.button('Calculate spectral and spatial occlusion',use_container_width=True):
                    with st.spinner('Calculating occlusion maps on CPU...'):
                        model=load_model(); band,heat,cls,conf=occlusion_xai(model,result['tensor'].to(DEVICE))
                        st.session_state['upload_xai']={'band':band,'heat':heat,'filename':upload.name}
                ex=st.session_state.get('upload_xai')
                if ex and ex['filename']==upload.name:
                    c1,c2=st.columns(2)
                    with c1:
                        fig,ax=plt.subplots(figsize=(8,4)); order=np.argsort(ex['band'])[::-1]; ax.bar(np.array(BANDS)[order],ex['band'][order]); ax.set_title('Spectral band occlusion sensitivity'); ax.set_ylabel('Confidence reduction'); ax.tick_params(axis='x',rotation=45); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
                    with c2:
                        fig,ax=plt.subplots(figsize=(6,5)); ax.imshow(ex['heat'],cmap='jet'); ax.set_title('Spatial occlusion sensitivity'); ax.axis('off'); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
                    st.caption('Perturbation-based sensitivity maps indicate output changes under the chosen occlusion baseline; they are not causal proof.')
        except Exception as e:
            st.error(f'Could not process image: {e}')
            st.info('Check the GeoTIFF has 13 bands, 64 × 64 pixels, and that spectral_statistics.npz is available.')

elif page=='Model Evaluation':
    st.markdown('<div class="section">HELD-OUT TEST EVALUATION</div>',unsafe_allow_html=True); st.subheader('Classification performance')
    if metrics:
        c=st.columns(4)
        for col,(name,key) in zip(c,[('Accuracy','accuracy'),('Macro precision','precision_macro'),('Macro recall','recall_macro'),('Macro F1','f1_macro')]):
            with col:
                v=metrics.get(key); metric(name, f'{float(v)*100:.2f}%' if v is not None else '—', 'Test-set metric')
        with st.expander('Raw evaluation metrics JSON'): st.json(metrics)
    else: st.warning(f'Missing {REPORTS/"evaluation_metrics.json"}')
    st.markdown('### Confusion matrix'); show_plot(PLOTS/'confusion_matrix.png')
    report=REPORTS/'classification_report.txt'
    st.markdown('### Classification report')
    if report.exists(): st.code(report.read_text(encoding='utf-8',errors='replace')); download(report)
    else: st.info('classification_report.txt not found.')
    df=read_csv(REPORTS/'class_wise_results.csv')
    if df is not None: st.markdown('### Class-wise results'); st.dataframe(df,use_container_width=True,hide_index=True)

elif page=='Spectral Analysis':
    st.markdown('<div class="section">SENTINEL-2 SPECTRAL INTERPRETABILITY</div>',unsafe_allow_html=True); st.subheader('Spectral band importance')
    st.markdown('### Overall band importance — 100 images'); show_plot(XAI100_PLOTS/'overall_band_importance_100.png')
    st.markdown('### Class-wise band importance'); show_plot(XAI100_PLOTS/'class_wise_band_importance.png')
    csv=first_existing(XAI100_REPORTS/'overall_band_importance.csv',XAI100/'overall_band_importance.csv')
    df=read_csv(csv)
    if df is not None: st.markdown('### Importance values'); st.dataframe(df,use_container_width=True,hide_index=True); download(csv)
    st.info('B11 was the most important band on average in the 100-image experiment. Importance is measured as confidence reduction after band occlusion.')

elif page=='Spatial Explainability':
    st.markdown('<div class="section">SPATIAL INTERPRETABILITY</div>',unsafe_allow_html=True); st.subheader('Influential image regions')
    st.markdown('### Overall spatial importance'); show_plot(XAI100_PLOTS/'overall_spatial_importance_100.png')
    st.markdown('### Class-wise spatial importance'); show_plot(XAI100_PLOTS/'class_wise_spatial_importance.png')
    st.markdown('### Individual sample explanations')
    if SPATIAL_SAMPLES.exists():
        imgs=sorted([p for p in SPATIAL_SAMPLES.iterdir() if p.suffix.lower() in {'.png','.jpg','.jpeg','.webp'}])
        if imgs:
            selected=st.selectbox('Select an explained sample',imgs,format_func=lambda p:p.name); st.image(str(selected),caption=selected.name,width='stretch')
        else: st.info('No individual spatial explanation images found.')
    else: st.info(f'Folder not found: {SPATIAL_SAMPLES}')

elif page=='100-Image Experiment':
    st.markdown('<div class="section">EXPLAINABILITY EXPERIMENT</div>',unsafe_allow_html=True); st.subheader('100-image experiment summary')
    if summary100:
        vals=[('Images analysed',str(summary100.get('number_of_images',100)),'Selected test images'),('Accuracy',f"{summary100.get('accuracy_on_selected_images',0):.2f}%",'Selected-image predictions'),('Average confidence',f"{summary100.get('average_prediction_confidence',0):.2f}%",'Mean softmax confidence'),('Execution time',f"{summary100.get('total_experiment_time_seconds','N/A')} s",'Recorded runtime')]
        cols=st.columns(4)
        for col,(n,v,note) in zip(cols,vals):
            with col: metric(n,v,note)
        st.write(''); a,b=st.columns(2)
        with a: metric('Correct predictions',str(summary100.get('correct_predictions','N/A')),'Selected images')
        with b: metric('Incorrect predictions',str(summary100.get('incorrect_predictions','N/A')),'Selected images')
        ca=summary100.get('class_wise_accuracy',{})
        if ca:
            st.markdown('### Class-wise accuracy'); d=pd.DataFrame(list(ca.items()),columns=['Class','Accuracy (%)']).sort_values('Accuracy (%)',ascending=False); st.bar_chart(d.set_index('Class'),y='Accuracy (%)',horizontal=True); st.dataframe(d.style.format({'Accuracy (%)':'{:.2f}%'}),use_container_width=True,hide_index=True)
        cd=summary100.get('class_distribution',{})
        if cd:
            st.markdown('### Selected-image class distribution'); d=pd.DataFrame(list(cd.items()),columns=['Class','Images']).sort_values('Images',ascending=False); st.bar_chart(d.set_index('Class'),y='Images')
        with st.expander('Full experiment summary JSON'): st.json(summary100)
    else: st.warning('summary_100_images.json not found.')
    pred_csv=first_existing(XAI100_REPORTS/'predictions_100.csv',XAI100/'predictions_100.csv')
    df=read_csv(pred_csv)
    if df is not None: st.markdown('### Individual predictions'); st.dataframe(df,use_container_width=True,hide_index=True); download(pred_csv)

elif page=='Reports & Downloads':
    st.markdown('<div class="section">PROJECT OUTPUTS</div>',unsafe_allow_html=True); st.subheader('Reports, tables and visualizations')
    files=[REPORTS/'evaluation_metrics.json',REPORTS/'classification_report.txt',REPORTS/'class_wise_results.csv',REPORTS/'test_results.csv',XAI100_REPORTS/'summary_100_images.json',XAI100_REPORTS/'predictions_100.csv',XAI100_REPORTS/'overall_band_importance.csv',XAI100_REPORTS/'xai_experiment_report.txt',XAI/'xai_explanation_report.json',XAI/'spectral_band_importance.csv']
    st.markdown('### Reports and tables')
    for p in files:
        if p.exists():
            c1,c2=st.columns([3,1])
            with c1: st.write(f'📄 `{p.relative_to(ROOT)}`')
            with c2: download(p)
    st.markdown('### Generated plots')
    plots=[PLOTS/'confusion_matrix.png',XAI100_PLOTS/'overall_band_importance_100.png',XAI100_PLOTS/'class_wise_band_importance.png',XAI100_PLOTS/'overall_spatial_importance_100.png',XAI100_PLOTS/'class_wise_spatial_importance.png',XAI/'spectral_band_importance.png',XAI/'xai_explanation.png']
    for p in plots:
        if p.exists():
            with st.expander(p.name): st.image(str(p),width='stretch'); download(p)
    st.caption('The dashboard reads existing output files and does not overwrite experiment results.')

elif page=='About Model':
    st.markdown('<div class="section">MODEL INFORMATION</div>',unsafe_allow_html=True); st.subheader('GeoConcept-XAI architecture')
    st.write('GeoConcept-XAI is a multispectral land-cover classification prototype based on EuroSAT Sentinel-2 imagery. It uses spectral and spatial feature learning followed by cross-attention fusion and a ten-class classifier.')
    st.markdown('### Land-cover classes'); st.dataframe(pd.DataFrame({'Class ID':range(len(CLASSES)),'Land-cover class':CLASSES}),use_container_width=True,hide_index=True)
    st.markdown('### Model configuration'); st.json({'Architecture':'CrossAttentionFusion','Classes':10,'Fusion dimension':256,'Attention heads':4,'Input bands':13,'Input dimensions':'64 x 64','Inference device':'CPU','Checkpoint':str(CHECKPOINT.relative_to(ROOT)),'Normalization statistics':str(STATS.relative_to(ROOT))})
    st.warning('High softmax confidence does not guarantee correctness. The 100-image experiment includes incorrect predictions, so confidence and explanation maps should be interpreted alongside held-out test metrics.')

st.divider(); st.markdown('<div style="text-align:center;color:#718198;font-size:11px;padding:8px 0 18px">GEOCONCEPT-XAI • MULTISPECTRAL LAND-COVER INTELLIGENCE • STREAMLIT</div>',unsafe_allow_html=True)
