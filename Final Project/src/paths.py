"""Local write boundary and deterministic evidence helpers."""
import sys,os,json,hashlib,stat
from pathlib import Path
ROOT=Path(__file__).absolute().parents[1]
BASE=ROOT.parent
def linked(p):
    return p.is_symlink() or p.is_junction() or (p.exists() and bool(getattr(p.lstat(),'st_file_attributes',0)&1024))
def target(p,base=BASE):
    p=Path(p).absolute()
    base=Path(base).absolute()
    if any(linked(q) for q in (p,*p.parents)) or '..' in p.parts or not p.resolve().is_relative_to(base.resolve()):
        raise ValueError('Destination outside analysis boundary or aliased')
    if p.is_file() and p.stat().st_nlink!=1:raise ValueError('Multiple links')
    return p
def directory(p):
    p=target(p)
    p.mkdir(exist_ok=True,parents=True)
    return p
def protect():
    if ROOT.name!='submission' or BASE.name.lower()=='ritter_final_project' or any(x.name.lower()=='ritter_final_project' for x in ROOT.parents):
        raise ValueError('Use a separate submission directory')
    target(ROOT)
    if not __debug__:raise RuntimeError('Assertions required')
    # Check existing output subtrees before libraries create their own files.
    for folder in [ROOT,BASE/'private'/'compute']:
        for root,dirs,files in os.walk(folder):
            for name in dirs+files:
                f=Path(root)/name
                if linked(f) or f.is_file() and f.stat().st_nlink!=1:raise ValueError('Untrusted output alias')
def sha(p):
    with Path(p).open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def save(p,obj):
    target(p).write_text(json.dumps(obj,indent=2,default=lambda x:x.item()),encoding='utf8')
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def csv(name,df):
    df.to_csv(target(RES/(name+'.csv')),index=False)
def read(name):
    import pandas as pd
    return pd.read_csv(RES/(name+'.csv'),float_precision='round_trip')
RES=ROOT/'results'
PAPER=ROOT/'paper'
WORK=BASE/'private'/'compute'
AUDIT=BASE/'private'/'audit'
def fingerprint(names):
    return hashlib.sha256(b''.join((ROOT/n).read_bytes() for n in names)).hexdigest()
def initialize():
    protect()
    for d in [RES,PAPER,WORK,AUDIT,WORK/'tmp',WORK/'mpl',WORK/'jup']:
        directory(d)
    for k in ['TMP','TEMP','TMPDIR']:os.environ[k]=str(WORK/'tmp')
    for k in ['IPYTHONDIR','JUPYTER_CONFIG_DIR','JUPYTER_DATA_DIR','JUPYTER_RUNTIME_DIR']:os.environ[k]=str(WORK/'jup')
    os.environ['MPLCONFIGDIR']=str(WORK/'mpl')
    for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    sys.dont_write_bytecode=True
