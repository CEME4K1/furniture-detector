"""Fine-tune a separate YOLO11n candidate. Never overwrite application weights."""
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from common import ROOT,DATA,BEST,write_json,NAMES
from nir_compare import scores

out=ROOT/'results'/'nir_20261212'
start=ROOT/'results/nir_extension_20261203/control/weights/best.pt'
candidate=out/'train/weights/best.pt'
params=dict(epochs=5,patience=3,freeze=10,optimizer='AdamW',lr0=0.00008,lrf=0.1,
            cos_lr=True,warmup_epochs=0.5,mosaic=0.0,scale=0.3,translate=0.08,
            seed=241,deterministic=True,amp=True,plots=True)
common=dict(data=str(DATA),imgsz=640,batch=16,device=0,workers=2,project=str(out))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def main():
    from ultralytics import YOLO
    import torch
    assert torch.cuda.is_available()
    print(torch.cuda.get_device_name(0),flush=True)
    state=out/'metrics.json'
    if not candidate.exists():
        if (out/'train').exists():raise FileExistsError(out)
        model=YOLO(str(start))
        assert list(model.names.values())==NAMES
        model.train(**common,**params,name='train')
    report=json.loads(state.read_text()) if state.exists() else {}
    for key,weights in [('app',BEST),('control',start),('candidate',candidate)]:
        row=report.setdefault(key,{'sha256':sha(weights)})
        assert row['sha256']==sha(weights)
        for split in ('val','test'):
            if split in row:continue
            val=YOLO(str(weights)).val(**{**common,'workers':0},split=split,name=key+'_'+split,plots=False,verbose=False)
            row[split]=scores(val)
            print(key,split,row[split],flush=True)
            write_json(state,report)
    for k in ['control','candidate']:
        v=report[k]['val']
        ref=report['app']['val']
        report[k]['eligible']=v['mAP50_95']-ref['mAP50_95']>=0.002 and all(v['per_class'][n]['AP50_95']>=ref['per_class'][n]['AP50_95']-0.03 for n in NAMES)
    report['selected']=max(['app']+[k for k in ['control','candidate'] if report[k]['eligible']],key=lambda k:report[k]['val']['mAP50_95'])
    write_json(state,report)
    print('Selected by validation:',report['selected'])
if __name__=='__main__':main()
