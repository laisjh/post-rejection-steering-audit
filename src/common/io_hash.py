from pathlib import Path
import json,hashlib,unicodedata
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def stem(t):
    return hashlib.sha256(' '.join(unicodedata.normalize('NFKC',t).split()).casefold().encode()).hexdigest()
def save(p,obj):
    p=Path(p)
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(p)
