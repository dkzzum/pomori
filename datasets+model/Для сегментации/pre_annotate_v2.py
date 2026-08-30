#!/usr/bin/env python3
"""Model-based pre-annotation for YOLO segmentation."""
import argparse, unicodedata
from pathlib import Path
import cv2, numpy as np

EXT={'.jpg','.jpeg','.png','.bmp','.webp'}
def key(s): return unicodedata.normalize('NFC',s).casefold()

def select_files(folder,manifest,n,all_files):
    actual={key(p.name):p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXT}
    if all_files or not manifest: return sorted(actual.values(),key=lambda p:key(p.name))
    names=[Path(x.strip()).name for x in manifest.read_text(encoding='utf-8-sig').splitlines()]
    missing=[x for x in names if key(x) not in actual]
    if missing: raise SystemExit(f'Manifest images not found ({len(missing)}): {missing[:5]}')
    return [actual[key(x)] for x in names[n:]]

def clean_mask(result,h,w,dilate,close,min_area):
    mask=np.zeros((h,w),np.uint8)
    if result.masks is not None:
        for m in result.masks.data.cpu().numpy():
            m=cv2.resize(m,(w,h),interpolation=cv2.INTER_NEAREST)>0.5; mask[m]=255
    if dilate: mask=cv2.dilate(mask,np.ones((dilate,dilate),np.uint8))
    if close: mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((close,close),np.uint8))
    n,lab,stats,_=cv2.connectedComponentsWithStats(mask,8); out=np.zeros_like(mask); threshold=min_area*h*w
    for i in range(1,n):
        if stats[i,cv2.CC_STAT_AREA]>=threshold: out[lab==i]=255
    return out

def polygons(mask,w,h,epsilon):
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); out=[]
    for c in contours:
        a=cv2.approxPolyDP(c,epsilon*cv2.arcLength(c,True),True)
        if len(a)>=3 and cv2.contourArea(a)>0: out.append([v for p in a[:,0] for v in (p[0]/w,p[1]/h)])
    return out

def main():
    p=argparse.ArgumentParser(description='YOLO model-based segmentation pre-annotation')
    p.add_argument('--weights',required=True); p.add_argument('--input',default='Фото для датастеа'); p.add_argument('--labels',default='labels_model'); p.add_argument('--viz',default='viz_model')
    p.add_argument('--manifest',default='labels_segmentation/train.txt'); p.add_argument('--manual-count',type=int,default=200); p.add_argument('--all',action='store_true'); p.add_argument('--no-viz',action='store_true')
    p.add_argument('--conf',type=float,default=.25); p.add_argument('--iou',type=float,default=.7); p.add_argument('--device',default=None)
    p.add_argument('--dilate',type=int,default=3); p.add_argument('--close',type=int,default=7); p.add_argument('--min-area',type=float,default=.00005); p.add_argument('--epsilon',type=float,default=.002)
    a=p.parse_args()
    try: from ultralytics import YOLO
    except ImportError: raise SystemExit('Ultralytics is not installed. Install it in your environment: pip install ultralytics')
    files=select_files(Path(a.input),Path(a.manifest) if a.manifest else None,a.manual_count,a.all); labels=Path(a.labels); viz=Path(a.viz); labels.mkdir(parents=True,exist_ok=True)
    if not a.no_viz: viz.mkdir(parents=True,exist_ok=True)
    model=YOLO(a.weights); total=empty=failed=poly_count=0
    for i,path in enumerate(files,1):
        img=cv2.imread(str(path));
        if img is None: failed+=1; print(f'[SKIP] unreadable: {path}'); continue
        kw=dict(source=str(path),conf=a.conf,iou=a.iou,verbose=False)
        if a.device is not None: kw['device']=a.device
        result=model.predict(**kw)[0]; h,w=img.shape[:2]; mask=clean_mask(result,h,w,a.dilate,a.close,a.min_area); polys=polygons(mask,w,h,a.epsilon); out=labels/(path.stem+'.txt')
        if polys: out.write_text('\n'.join('0 '+' '.join(f'{x:.6f}' for x in q) for q in polys)+'\n',encoding='utf-8'); poly_count+=len(polys)
        elif out.exists(): out.unlink()
        if not polys: empty+=1
        if not a.no_viz:
            overlay=img.copy(); overlay[mask>0]=(0,0,255); cv2.imwrite(str(viz/(path.stem+'.jpg')),cv2.addWeighted(img,.65,overlay,.35,0))
        total+=1
        if i%25==0 or i==len(files): print(f'[{i}/{len(files)}] labels={total-empty} empty={empty}')
    print(f'processed={total} labeled={total-empty} empty={empty} polygons={poly_count} failed={failed}')

if __name__=='__main__': main()
