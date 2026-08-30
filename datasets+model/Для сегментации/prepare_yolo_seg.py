#!/usr/bin/env python3
"""Prepare a clean YOLO segmentation dataset from the manual manifest prefix."""
import argparse, re, shutil, unicodedata
from pathlib import Path


def key(name):
    return unicodedata.normalize('NFC', name).casefold()


def polygon_area(vals):
    pts=list(zip(vals[::2], vals[1::2])); return abs(sum(x1*y2-x2*y1 for (x1,y1),(x2,y2) in zip(pts,pts[1:]+pts[:1])))/2


def validate_label(path):
    good=[]; errors=[]
    for no,line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(),1):
        p=line.split()
        if not p: continue
        try: vals=[float(x) for x in p[1:]]
        except ValueError: errors.append(f'{path.name}:{no}: non-numeric'); continue
        if p[0] != '0' or len(vals)<6 or len(vals)%2 or any(not 0<=x<=1 for x in vals) or polygon_area(vals)<=1e-8:
            errors.append(f'{path.name}:{no}: invalid class/points/range/area')
        else: good.append(line)
    return good,errors


def tower_id(name):
    parts = Path(name).stem.split('_')
    if len(parts) >= 4 and parts[-2].isdigit() and len(parts[-2]) == 4:
        return '_'.join(parts[:-2])
    return '_'.join(parts[:-1]) if len(parts) > 1 else parts[0]


def link_or_copy(src,dst):
    try: dst.symlink_to(src.resolve())
    except OSError: shutil.copy2(src,dst)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--manifest',default='labels_segmentation/train.txt'); ap.add_argument('--images',default='Фото для датастеа')
    ap.add_argument('--labels',default='labels_segmentation/labels/train'); ap.add_argument('--output',default='dataset_clean')
    ap.add_argument('--manual-count',type=int,default=200); ap.add_argument('--val-ratio',type=float,default=.2); ap.add_argument('--seed',type=int,default=42); ap.add_argument('--force',action='store_true')
    a=ap.parse_args(); out=Path(a.output)
    if out.exists() and any(out.iterdir()) and not a.force: raise SystemExit(f'Output is not empty: {out}; use --force')
    image_map={key(p.name):p for p in Path(a.images).iterdir() if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp'}}
    label_map={key(p.name):p for p in Path(a.labels).glob('*.txt')}
    records=[]; errors=[]
    lines=Path(a.manifest).read_text(encoding='utf-8-sig').splitlines()[:a.manual_count]
    for raw in lines:
        name=Path(raw.strip()).name; ik=key(name); lk=key(Path(name).stem+'.txt')
        if ik not in image_map: errors.append(f'missing image: {name}'); continue
        if lk not in label_map:
            # Missing annotation is a valid empty image in YOLO datasets.
            records.append((name,image_map[ik],None,[],tower_id(name)))
            continue
        valid,bad=validate_label(label_map[lk]); errors += bad
        if not bad: records.append((name,image_map[ik],label_map[lk],valid,tower_id(name)))
    if errors: raise SystemExit('Validation failed ('+str(len(errors))+'): '+'; '.join(errors[:8]))
    import random
    groups=sorted({r[4] for r in records}); random.Random(a.seed).shuffle(groups)
    target=max(1,round(len(groups)*a.val_ratio)); val=set(groups[:target]); splits={'train':[], 'val':[]}
    for r in records: splits['val' if r[4] in val else 'train'].append(r)
    for split,items in splits.items():
        (out/'images'/split).mkdir(parents=True,exist_ok=True); (out/'labels'/split).mkdir(parents=True,exist_ok=True)
        for name,im,lab,valid,_ in items:
            link_or_copy(im,out/'images'/split/name)
            label_text=('\n'.join(valid)+'\n') if valid else ''
            (out/'labels'/split/(Path(name).stem+'.txt')).write_text(label_text,encoding='utf-8')
        (out/f'{split}.txt').write_text('\n'.join(str((out/'images'/split/x[0]).resolve()) for x in items)+'\n',encoding='utf-8')
    (out/'data.yaml').write_text(f'path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: defect\n',encoding='utf-8')
    print(f'validated={len(records)} groups={len(groups)} train={len(splits["train"])} val={len(splits["val"])} output={out}')

if __name__=='__main__': main()
