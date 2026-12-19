"""Road damage inference. Use only trusted team weights and source files."""
from rd_settings import ROOT
from time import perf_counter
from tempfile import TemporaryDirectory
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps
import sys, gc
import numpy as np

stages = ["Transfer Learning","Fine-Tuning","Improved","Final"]
TASKS = {
 "damage_type": [f"Joud ResNet50 {k}" for k in stages[:3]]
 + [f"Hoda EfficientNet {k}" for k in stages]
 + [f"Lama MobileNetV2 {k}" for k in stages],
 "damage_severity": [],
 "detection":["YOLOv8n","RetinaNet","SSD300"],
 "segmentation":["MobileNetV2 U-Net","FCN-ResNet50","U-Net ResNet34"],
 "fusion":["Feature Fusion","Model Fusion"]}
for owner,methods in [("Joud",["HOG","Gabor"]),("Hoda",["LBP","ORB"]),("Lama",["HOG","SIFT"])]:
    group=TASKS["damage_severity" if owner=="Lama" else "damage_type"]
    group.extend([owner+" CNN "+k+" Dropout" for k in ("without","with")])
    group.extend([f"{owner} {m} {k}" for m in methods for k in ("KNN","SVM","ANN")])
CATALOG={m:t for t,names in TASKS.items() for m in names}

def run_one(path, name):
    task=CATALOG[name]
    if task=="fusion":
        import fusion
        return (fusion.predict_model_fusion(path) if name=="Model Fusion" else fusion.run(path,name))
    if task=="detection":
        import detection
        return detection.run(path,name)
    if task=="segmentation":
        import segmentation
        return segmentation.run(path,name)
    import classification as c
    predict = c.cnn if " CNN " in name else c.handcrafted if name.endswith((" ANN"," KNN"," SVM")) else c.deep
    return predict(path,name)

def analyze(image, models=None):
    """Pass one name, a list, or 'all'. Default runs all sequentially."""
    start=perf_counter()
    names=list(CATALOG) if models is None or models=="all" else ([models] if isinstance(models,str) else list(models))
    if not names or set(names)-CATALOG.keys():
        raise ValueError("Choose a model in TASKS")
    out={t:{} for t in TASKS}
    out.update(errors={},timings_ms={})
    with TemporaryDirectory() as folder:
        with Image.open(image) as im:
            if im.format not in ("PNG","JPEG") or im.width*im.height>16000000:
                raise ValueError("Use a JPEG or PNG up to 16 megapixels.")
            original=ImageOps.exif_transpose(im).convert("RGB")
            path=str(Path(folder)/"input.png")
            original.save(path)
        out["original"]=original
        for name in dict.fromkeys(names):
            tick=perf_counter()
            try:
                result=run_one(path,name)
                out[CATALOG[name]][name]=result
                if name in TASKS["fusion"]:
                    out[name.lower().replace(" ","_")]=result
            except Exception as e:
                out["errors"][name]=f"{type(e).__name__}: {e}"
            finally:
                out["timings_ms"][name]=round(1000*(perf_counter()-tick),2)
                if "tensorflow" in sys.modules:
                    sys.modules["tensorflow"].keras.backend.clear_session()
                gc.collect()
    out["analysis_ms"]=round(1000*(perf_counter()-start),2)
    return out

def panels(out):
    yield "Original",out["original"]
    for name,boxes in out["detection"].items():
        im=out["original"].copy()
        draw=ImageDraw.Draw(im)
        for b in boxes:
            x,y,u,v=b["box"]
            draw.rectangle((x,y,u,v),outline="#00ffe0",width=3)
            draw.text((x,max(y-14,0)),f"{b['label']} {b['confidence']:.0%}",fill="white",stroke_width=2,stroke_fill="black")
        yield f"{name} · {len(boxes)} boxes",im
    for name,mask in out["segmentation"].items():
        from segmentation import make_overlay
        colors={1:(244,50,50),2:(20,255,100)} if name=="FCN-ResNet50" else {1:(255,161,0)}
        yield f"{name} · {(mask>0).mean():.2%} damage",Image.fromarray(make_overlay(out["original"],mask,colors))

def rows(out):
    for task in ("damage_type","damage_severity","fusion"):
        for name,p in out[task].items():
            yield {"Task":task,"Model":name,"Prediction":p["label"],"Confidence":f"{p['confidence']:.2%}","Time (ms)":out["timings_ms"][name]}
