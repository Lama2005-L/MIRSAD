from model_registry import REGISTRY
from rd_settings import *
import numpy as np
from PIL import Image

def run(path, choice):
    if choice=="YOLOv8n":
        from ultralytics import YOLO
        net = REGISTRY.get(
            ("detection", "YOLOv8n"),
            lambda: YOLO(
                str(JOUD/"Joud_YOLOv8n_Final-2.pt")
            )
        )
        r=net.predict(source=path,imgsz=640,conf=0.25,device="cpu",verbose=False)[0]
        return [dict(box=b.xyxy[0].tolist(),label=r.names[int(b.cls.item())],confidence=float(b.conf.item())) for b in r.boxes]
    if choice=="SSD300":
        import torch
        import torchvision

        from torchvision.models.detection import ssd300_vgg16

        # Use GPU if available
        hoda_ssd_device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        def load_ssd300():
            # Rebuild the same SSD300 architecture used during training
            hoda_ssd_model = ssd300_vgg16(
                weights=None,
                weights_backbone=None,
                num_classes=4
            )

            # Load the saved model weights
            ssd_checkpoint_path = find("ssd300_best.pth",HODA)

            ssd_checkpoint = torch.load(
                ssd_checkpoint_path,
                map_location=hoda_ssd_device,
                weights_only=True
            )

            hoda_ssd_model.load_state_dict(ssd_checkpoint)

            # Move the model to the selected device
            hoda_ssd_model = hoda_ssd_model.to(hoda_ssd_device)
            hoda_ssd_model.eval()
            return hoda_ssd_model

        hoda_ssd_model = REGISTRY.get(
            ("detection", "SSD300"),
            load_ssd300
        )

        # Detection class names
        hoda_ssd_class_names = {
            1: "Pothole",
            2: "Crack",
            3: "Manhole"
        }
        from torchvision.transforms.functional import to_tensor
        def detect_ssd300(path, confidence_threshold=0.5):

            image = Image.open(path).convert("RGB")

            image_tensor = to_tensor(image).to(hoda_ssd_device)

            with torch.no_grad():
                prediction = hoda_ssd_model([image_tensor])[0]

            results = []

            for box, label, score in zip(
                prediction["boxes"],
                prediction["labels"],
                prediction["scores"]
            ):

                if score.item() < confidence_threshold:
                    continue

                results.append({
                    "label": hoda_ssd_class_names[label.item()],
                    "confidence": float(score.item()),
                    "box": box.cpu().tolist()
                })

            return image, results
        return detect_ssd300(path,0.25)[1]
    import torch
    from torchvision.models.detection import retinanet_resnet50_fpn
    from torchvision.models.detection.retinanet import RetinaNetClassificationHead
    from torchvision.transforms.functional import to_tensor
    weights_path=LAMA/"Assignment2/best_retinanet.pth"
    retina_labels = ["Pothole", "Crack", "Manhole"]
    confidence_threshold = 0.25

    def load_retinanet():
        lama_retinanet = retinanet_resnet50_fpn(
            weights=None,
            weights_backbone=None,
            min_size=640,
            max_size=640,
        )
        lama_retinanet.head.classification_head = RetinaNetClassificationHead(
            lama_retinanet.backbone.out_channels,
            lama_retinanet.head.classification_head.num_anchors,
            len(retina_labels),
        )
        lama_retinanet.load_state_dict(
            torch.load(weights_path, map_location="cpu", weights_only=True)
        )
        lama_retinanet.eval()
        return lama_retinanet

    lama_retinanet = REGISTRY.get(
        ("detection", "RetinaNet"),
        load_retinanet
    )


    def predict_retinanet(image):
        with torch.inference_mode():
            prediction = lama_retinanet([to_tensor(image)])[0]

        keep = prediction["scores"] >= confidence_threshold
        return [
            {
                "box": box.tolist(),
                "label": retina_labels[int(label)],
                "confidence": float(score),
            }
            for box, label, score in zip(
                prediction["boxes"][keep],
                prediction["labels"][keep],
                prediction["scores"][keep],
            )
        ]
    return predict_retinanet(Image.open(path).convert("RGB"))