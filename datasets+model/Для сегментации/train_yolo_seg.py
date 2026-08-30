#!/usr/bin/env python3
"""Train an Ultralytics YOLO segmentation model."""
import argparse


def main():
    p=argparse.ArgumentParser(description='Train YOLO segmentation model')
    p.add_argument('--data',default='dataset_clean/data.yaml'); p.add_argument('--model',default='yolo11n-seg.pt')
    p.add_argument('--epochs',type=int,default=100); p.add_argument('--imgsz',type=int,default=640); p.add_argument('--batch',type=int,default=8)
    p.add_argument('--device',default=None); p.add_argument('--project',default='runs/segment'); p.add_argument('--name',default='defect')
    a=p.parse_args()
    try: from ultralytics import YOLO
    except ImportError: raise SystemExit('Ultralytics is not installed. Install it in your environment: pip install ultralytics')
    kwargs=dict(data=a.data,epochs=a.epochs,imgsz=a.imgsz,batch=a.batch,project=a.project,name=a.name)
    if a.device is not None: kwargs['device']=a.device
    YOLO(a.model).train(**kwargs)

if __name__=='__main__': main()
