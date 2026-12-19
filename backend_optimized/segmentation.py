from model_registry import REGISTRY
from rd_settings import *
import numpy as np
from PIL import Image
def resize_mask(mask, size):
    return np.asarray(
        Image.fromarray(mask.astype(np.uint8)).resize(
            size, Image.Resampling.NEAREST
        )
    )
def make_overlay(image, mask, colors):
    overlay = np.array(image)
    for class_id, color in colors.items():
        selected = mask == class_id
        overlay[selected] = (
            0.55 * overlay[selected] + 0.45 * np.asarray(color)
        ).astype(np.uint8)
    return overlay

def run(path, choice):
    original=Image.open(path).convert("RGB")
    if choice=="MobileNetV2 U-Net":
        from zipfile import ZipFile

        import matplotlib.pyplot as plt
        import tensorflow as tf

        from tensorflow.keras import layers

        def load_mobilenet_unet():
            # Extract the trained weights
            zip_path = JOUD/"Joud_Segmentation_Final_Results.zip"
            weights_path = CACHE/"mobilenet_unet_transfer_best.weights.h5"

            with ZipFile(zip_path) as archive:
                member = next(
                    name for name in archive.namelist()
                    if Path(name).name == weights_path.name
                    and not name.startswith("__MACOSX/")
                )
                weights_path.write_bytes(archive.read(member))

            # Rebuild the segmentation model
            inputs = layers.Input(shape=(224, 224, 3))
            x = layers.Rescaling(1.0 / 127.5, offset=-1)(inputs)

            backbone = tf.keras.applications.MobileNetV2(
                input_shape=(224, 224, 3),
                include_top=False,
                weights=None
            )

            skip_names = [
                "block_1_expand_relu",
                "block_3_expand_relu",
                "block_6_expand_relu",
                "block_13_expand_relu",
                "block_16_project",
            ]

            encoder = tf.keras.Model(
                backbone.input,
                [backbone.get_layer(name).output for name in skip_names],
                name="MobileNetV2_Encoder"
            )
            encoder.trainable = False
            skip_1, skip_2, skip_3, skip_4, x = encoder(x)

            for skip, filters in zip(
                [skip_4, skip_3, skip_2, skip_1], [256, 128, 64, 32]
            ):
                x = layers.Conv2DTranspose(filters, 3, strides=2, padding="same")(x)
                x = layers.Concatenate()([x, skip])
                x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
                x = layers.BatchNormalization()(x)
                x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
                x = layers.BatchNormalization()(x)

            x = layers.Conv2DTranspose(
                16, 3, strides=2, padding="same", activation="relu"
            )(x)
            outputs = layers.Conv2D(1, 1, activation="sigmoid")(x)

            segmentation_model = tf.keras.Model(inputs, outputs, name="MobileNetV2_UNet")
            segmentation_model.load_weights(str(weights_path))
            return segmentation_model

        segmentation_model = REGISTRY.get(
            ("segmentation", "MobileNetV2 U-Net"),
            load_mobilenet_unet
        )

        # Predict on the same image used for YOLO
        original = Image.open(path).convert("RGB")
        resized = original.resize((224, 224), Image.Resampling.BILINEAR)
        batch = np.asarray(resized, dtype=np.float32)[None, ...]

        probabilities = segmentation_model(batch, training=False).numpy()[0, :, :, 0]
        mask = (probabilities >= 0.5).astype(np.uint8) * 255
        mask = np.asarray(
            Image.fromarray(mask).resize(original.size, Image.Resampling.NEAREST)
        ) > 0

        overlay = np.array(original)
        overlay[mask] = (0.55 * overlay[mask] + 0.45 * np.array([0, 255, 0])).astype(np.uint8)
        return mask.astype(np.uint8)
    if choice=="U-Net ResNet34":
        import segmentation_models_pytorch as smp
        import torch
        import matplotlib.pyplot as plt


        from torchvision import transforms

        # Use separate variable names to avoid conflicts with Joud's code
        hoda_unet_device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        def load_resnet34_unet():
            hoda_unet_model = smp.Unet(
                encoder_name="resnet34",
                encoder_weights=None,
                in_channels=3,
                classes=1,
                activation=None
            )

            hoda_unet_checkpoint = find("UNet_Best_Model.pth",HODA)

            hoda_unet_model.load_state_dict(
                torch.load(
                    hoda_unet_checkpoint,
                    map_location=hoda_unet_device,
                    weights_only=True
                )
            )

            hoda_unet_model = hoda_unet_model.to(hoda_unet_device)
            hoda_unet_model.eval()
            return hoda_unet_model

        hoda_unet_model = REGISTRY.get(
            ("segmentation", "U-Net ResNet34"),
            load_resnet34_unet
        )

        # Use the same preprocessing applied during training
        hoda_unet_preprocess = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        def segment_with_unet(path, confidence_threshold=0.5):
            image = Image.open(path).convert("RGB")

            input_tensor = hoda_unet_preprocess(image).unsqueeze(0)
            input_tensor = input_tensor.to(hoda_unet_device)

            with torch.no_grad():
                output = hoda_unet_model(input_tensor)
                probability = torch.sigmoid(output)
                prediction = (probability >= confidence_threshold).float()

            predicted_mask = prediction.squeeze().cpu().numpy()
            resized_image = image.resize((256, 256))

            return resized_image, predicted_mask


        # Test using the same image used for SSD300
        return resize_mask(segment_with_unet(path)[1],original.size)
    import torch
    from torchvision import transforms
    from torchvision.models.segmentation import fcn_resnet50
    fcn_weights_path=LAMA/"Assignment2/best_fcn.pth"
    def load_fcn_resnet50():
        lama_fcn = fcn_resnet50(
            weights=None,
            weights_backbone=None,
            num_classes=3,
            aux_loss=False,
        )
        lama_fcn.load_state_dict(
            torch.load(fcn_weights_path, map_location="cpu", weights_only=True)
        )
        lama_fcn.eval()
        return lama_fcn

    lama_fcn = REGISTRY.get(
        ("segmentation", "FCN-ResNet50"),
        load_fcn_resnet50
    )

    lama_fcn_preprocess = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


    def predict_lama_fcn(image):
        batch = lama_fcn_preprocess(image).unsqueeze(0)
        with torch.inference_mode():
            logits = lama_fcn(batch)["out"]
            return logits.argmax(dim=1)[0].numpy()
    return resize_mask(predict_lama_fcn(original),original.size)