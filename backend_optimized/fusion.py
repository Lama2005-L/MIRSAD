from model_registry import REGISTRY
from rd_settings import *
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras import layers
import cv2, joblib, gc,time
from skimage.feature import hog
FUSION_DIR=ROOT/"Fusion"
MF_ROOT=FUSION_DIR/"Model_Fusion"
MF_CLASSES=np.array(["Crack","Pothole","Surface Erosion"])
def extract_fusion_hog(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(image_path)

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.resize(gray, (128, 128))

    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True
    )

    return features.astype(np.float32)
def load_fusion_image(image_path):

    image = tf.io.read_file(image_path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image = tf.image.resize(
        image,
        (224, 224)
    )

    image = tf.keras.applications.resnet50.preprocess_input(
        image
    )

    return image
def build_test_resnet():

    augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.10),
        layers.RandomContrast(0.10)
    ])

    base = tf.keras.applications.ResNet50(
        weights=None,
        include_top=False,
        input_shape=(224, 224, 3)
    )

    inputs = layers.Input(shape=(224, 224, 3))

    x = augmentation(inputs)

    x = layers.Lambda(
        tf.keras.applications.resnet50.preprocess_input
    )(x)

    x = base(x, training=False)

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dropout(0.40)(x)

    outputs = layers.Dense(
        3, activation="softmax"
    )(x)

    return tf.keras.Model(inputs, outputs)
def build_test_mobilenet():

    base = tf.keras.applications.MobileNetV2(
        weights=None,
        include_top=False,
        input_shape=(224, 224, 3)
    )

    model = tf.keras.Sequential([
        base,
        layers.GlobalAveragePooling2D(),
        layers.Dense(3, activation="softmax")
    ])

    model.build((None, 224, 224, 3))

    return model
def build_test_efficientnet():

    base = tf.keras.applications.EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )

    inputs = layers.Input(shape=(224, 224, 3))

    x = base(inputs, training=False)

    x = layers.GlobalAveragePooling2D()(x)

    outputs = layers.Dense(
        3, activation="softmax"
    )(x)

    return tf.keras.Model(inputs, outputs)
def predict_model_fusion(image_path):

    start_time = time.perf_counter()

    # Load original image
    image = tf.io.read_file(str(image_path))

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image = tf.image.resize(
        image,
        (224, 224)
    )

    image = tf.cast(image, tf.float32)

    image = tf.expand_dims(
        image,
        axis=0
    )

    architecture_probabilities = []

    # Use the same model builders as final testing
    configurations = {
        "ResNet50": (
            build_test_resnet,
            "resnet50"
        ),

        "MobileNetV2": (
            build_test_mobilenet,
            "mobilenetv2"
        ),

        "EfficientNetB0": (
            build_test_efficientnet,
            "efficientnet"
        )
    }

    for name, (builder, prefix) in configurations.items():

        fold_probs = []

        if name == "MobileNetV2":

            model_input = (
                tf.keras.applications.mobilenet_v2
                .preprocess_input(image)
            )

        else:
            model_input = image

        # Load each fold and predict
        for fold in range(1, 6):

            weight_path = (
                MF_ROOT / name /
                f"{prefix}_fold_{fold}.weights.h5"
            )

            def load_fold_model():

                fold_model = builder()

                fold_model.load_weights(
                    str(weight_path)
                )

                return fold_model

            model = REGISTRY.get(
                ("model_fusion", name, fold),
                load_fold_model
            )

            probabilities = model(
                model_input,
                training=False
            ).numpy()[0]

            fold_probs.append(probabilities)

        # Average architecture predictions
        architecture_mean = np.mean(
            fold_probs,
            axis=0
        )

        architecture_probabilities.append(
            architecture_mean
        )

        del model, fold_probs

        gc.collect()

    # Equal-weight Soft Voting
    final_probabilities = np.mean(
        architecture_probabilities,
        axis=0
    )

    assert np.isfinite(final_probabilities).all()

    assert np.isclose(
        final_probabilities.sum(),
        1,
        atol=1e-5
    )

    predicted_index = int(
        np.argmax(final_probabilities)
    )

    inference_time = (
        time.perf_counter() - start_time
    ) * 1000

    return {
        "label": str(MF_CLASSES[predicted_index]),

        "confidence": float(
            final_probabilities[predicted_index]
        ),

        "probabilities": {
            str(name): float(prob)
            for name, prob in zip(
                MF_CLASSES,
                final_probabilities
            )
        },

        "inference_ms": inference_time
    }

def run(path, choice):
    if choice=="Model Fusion":
        return predict_model_fusion(path)
    def load_feature_resnet():

        model = tf.keras.applications.ResNet50(
            weights="imagenet",
            include_top=False,
            pooling="avg",
            input_shape=(224, 224, 3)
        )

        model.trainable = False

        return model

    fusion_resnet = REGISTRY.get(
        ("feature_fusion", "ResNet50"),
        load_feature_resnet
    )

    feature_fusion_model = REGISTRY.get(
        ("feature_fusion", "SVM"),
        lambda: joblib.load(
            FUSION_DIR / "feature_fusion_svm.joblib"
        )
    )

    fusion_class_names = [
        "Crack",
        "Pothole",
        "Surface Erosion"
    ]
    def predict_feature_fusion(image_path):

        # Extract HOG features
        hog_features = extract_fusion_hog(
            str(image_path)
        )

        # Extract ResNet50 features
        image = load_fusion_image(
            str(image_path)
        )

        image = tf.expand_dims(image, axis=0)

        deep_features = fusion_resnet(
            image,
            training=False
        ).numpy().flatten()

        # Combine features
        combined_features = np.concatenate([
            hog_features,
            deep_features
        ]).reshape(1, -1)

        assert combined_features.shape == (1, 10148)

        # Predict class and confidence
        prediction = feature_fusion_model.predict(
            combined_features
        )[0]

        probabilities = feature_fusion_model.predict_proba(
            combined_features
        )[0]

        class_position = list(
            feature_fusion_model.classes_
        ).index(prediction)

        confidence = float(
            probabilities[class_position]
        )

        return {
            "label": fusion_class_names[int(prediction)],
            "confidence": confidence
        }
    return predict_feature_fusion(path)