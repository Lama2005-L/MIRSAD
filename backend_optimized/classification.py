from model_registry import REGISTRY


def cached_keras_load(path, **kwargs):

    key = ("keras", str(path))

    return REGISTRY.get(
        key,
        lambda: tf.keras.models.load_model(
            path, **kwargs
        )
    )


def cached_joblib_load(path):

    key = ("joblib", str(path))

    return REGISTRY.get(
        key,
        lambda: joblib.load(path)
    )



from rd_settings import *
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras import layers
import cv2, joblib, json
from zipfile import ZipFile
from skimage.feature import hog, local_binary_pattern
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from tensorflow import keras
classification_labels = classes = ["Crack","Pothole","Surface Erosion"]
lama_a1_dir = LAMA / "Assignment1"
lama_models_dir = LAMA / "Assignment2"

def unpack(filename):
    target = CACHE / filename
    if not target.exists():
        with ZipFile(JOUD/"joud_assignment1_models.zip") as archive:
            target.write_bytes(archive.read(filename))
    return target

def build_resnet_classifier(unfreeze_last, improved=False):
    backbone = ResNet50(
        weights=None,
        include_top=False,
        input_shape=(224, 224, 3),
    )

    for layer in backbone.layers[:-unfreeze_last]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    inputs = layers.Input(shape=(224, 224, 3))
    x = inputs

    if improved:
        augmentation = tf.keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.10),
            layers.RandomContrast(0.10),
        ], name="data_augmentation")
        x = augmentation(x)

    x = layers.Lambda(preprocess_input)(x)
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)

    if improved:
        x = layers.Dropout(0.40)(x)

    outputs = layers.Dense(len(classification_labels), activation="softmax")(x)
    return tf.keras.Model(inputs, outputs)
def build_effnet():
    base = keras.applications.EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )

    inputs = keras.Input(shape=(224, 224, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    outputs = layers.Dense(3, activation="softmax")(x)

    return keras.Model(inputs, outputs)
effnet_files = {
    "EfficientNet Transfer Learning": "Transfer_Learning_EfficientNetB0_Best_Model.weights.h5",
    "EfficientNet Fine-Tuning": "FineTuning_Before_Improvement_EfficientNetB0_FineTuned_Best_Model.weights.h5",
    "EfficientNet Improved": "FineTuning_After_Improvement_EfficientNetB0_Augmented_Best_Model.weights.h5",
    "EfficientNet Final": "Final_Model_Test_Set_EfficientNetB0_T3.2_FineTuned_Best.weights.h5",
}


# Load all four models
lama_labels = ("Crack", "Pothole", "Surface Erosion")

lama_model_files = {
    "Lama MobileNetV2 Transfer Learning": "transfer_learning_v3.keras",
    "Lama MobileNetV2 Fine-Tuning": "fine_tuning_v3.keras",
    "Lama MobileNetV2 Improved": "improved_model_v3.keras",
    "Lama MobileNetV2 Final": "final_model_v3.keras",
}

def deep(path, choice):
    if choice.startswith("Joud"):
        key = choice.removeprefix("Joud ResNet50 ")
        if key == "Transfer Learning":
            net = cached_keras_load(JOUD/"resnet50_transfer_best.keras",custom_objects={"preprocess_input":preprocess_input},compile=False)
        else:
            improved = key == "Improved"
            def load_resnet():
                model = build_resnet_classifier(
                    15 if improved else 30,
                    improved
                )
                model.load_weights(str(JOUD/("resnet50_improved_best.weights.h5" if improved else "resnet50_fine_tuning_best.weights.h5")))
                return model

            net = REGISTRY.get(
                ("resnet_classifier", choice),
                load_resnet
            )
        resnet_classifiers = {key:net}
        def classify_image(image_path):
            image = tf.io.decode_image(
                tf.io.read_file(image_path),
                channels=3,
                expand_animations=False,
            )
            batch = tf.image.resize(image, (224, 224))[None, ...]

            results = {}
            for name, model in resnet_classifiers.items():
                probabilities = model(batch, training=False).numpy()[0]
                index = int(probabilities.argmax())
                results[name] = {
                    "label": classification_labels[index],
                    "confidence": float(probabilities[index]),
                }

            return results
        return classify_image(path)[key]
    if choice.startswith("Hoda"):
        key = choice.removeprefix("Hoda ")
        def load_effnet():
            model = build_effnet()
            model.load_weights(
                str(find(effnet_files[key], HODA))
            )
            return model

        net = REGISTRY.get(
            ("efficientnet_classifier", choice),
            load_effnet
        )
        effnets = {key:net}
        def classify_effnet(path):
            img = tf.io.decode_image(
                tf.io.read_file(path),
                channels=3,
                expand_animations=False
            )

            batch = tf.image.resize(img, (224, 224))[None, ...]

            results = {}

            for name, model in effnets.items():
                probabilities = model(batch, training=False).numpy()[0]
                predicted_index = int(probabilities.argmax())

                results[name] = {
                    "label": classes[predicted_index],
                    "confidence": float(probabilities[predicted_index])
                }

            return results
        return classify_effnet(path)[key]
    lama_classifiers = {choice:cached_keras_load(lama_models_dir/lama_model_files[choice],compile=False)}
    def classify_lama_a2(image_path):
        image = tf.io.decode_image(
            tf.io.read_file(str(image_path)),
            channels=3,
            expand_animations=False,
        )
        image = tf.image.resize(image, (224, 224))
        batch = mobilenet_preprocess(image)[None, ...]

        results = {}
        for name, model in lama_classifiers.items():
            probabilities = model(batch, training=False).numpy()[0]
            index = int(probabilities.argmax())
            results[name] = {
                "label": lama_labels[index],
                "confidence": float(probabilities[index]),
            }

        return results
    return classify_lama_a2(path)[choice]
def prepare_gray(path):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if gray is None:
        raise ValueError(f"Could not read image: {path}")

    h, w = gray.shape
    s = 256 / max(h, w)

    nw = max(1,int(w*s))
    nh = max(1,int(h*s))

    gray = cv2.resize(gray, (nw, nh))

    top = (256 - nh) // 2
    left = (256 - nw) // 2

    return cv2.copyMakeBorder(
        gray,
        top,
        256 - nh - top,
        left,
        256 - nw - left,
        cv2.BORDER_REFLECT
    )

# Extract LBP features
def lbp_features(gray):
    lbp = local_binary_pattern(
        gray,
        24,
        3,
        method="uniform"
    )

    hist, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(0, 27)
    )

    hist = hist.astype("float")

    return (hist / (hist.sum() + 1e-7))[None, :]

# Extract ORB features
orb = cv2.ORB_create(nfeatures=500)

def orb_features(gray):
    _, descriptors = orb.detectAndCompute(gray, None)

    if descriptors is None:
        return np.zeros((1, 64))

    return np.concatenate([
        descriptors.mean(axis=0),
        descriptors.std(axis=0)
    ])[None, :]

# Run all eight Assignment 1 models on one image

def cnn(path, choice):
    key = choice.split(" ",1)[1]
    if choice.startswith("Joud"):
        filename = "cnn_no_dropout.keras" if "without" in key else "cnn_with_dropout.keras"
        cnn_models = {key:cached_keras_load(unpack(filename),compile=False)}
        cnn_labels = classes
        def classify_with_cnn(image_path):
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Could not read image: {image_path}")

            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, (128, 128))
            batch = (image.astype("float32") / 255.0)[None, ...]

            results = {}
            for name, model in cnn_models.items():
                probabilities = model(batch, training=False).numpy()[0]
                index = int(probabilities.argmax())
                results[name] = {
                    "label": cnn_labels[index],
                    "confidence": float(probabilities[index]),
                }

            return results
        return classify_with_cnn(path)[key]
    if choice.startswith("Hoda"):
        kind = "Without" if "without" in key else "With"
        net = cached_keras_load(find(f"Final_Table_Results_CNN_2Layers_{kind}_Dropout.keras",HODA),compile=False)
        p = net((prepare_gray(path).astype("float32")/255)[None,:,:,None],training=False).numpy()[0]
        return dict(label=classes[p.argmax()],confidence=float(p.max()))
    with (lama_a1_dir / "cnn_preprocessing_config.json").open(
        encoding="utf-8-sig"
    ) as config_file:
        lama_cnn_config = json.load(config_file)

    lama_cnn_labels = {
        index: label
        for label, index in lama_cnn_config["class_mapping"].items()
    }

    lama_cnn_files = {
        "Lama CNN without Dropout": "cnn_no_dropout.keras",
        "Lama CNN with Dropout": "cnn_dropout.keras",
    }
    lama_cnn_models = {choice:cached_keras_load(lama_a1_dir/lama_cnn_files[choice],compile=False)}
    def classify_lama_cnn(image_path):
        # cv2.imread loads the image in BGR, as used in training.
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        image = cv2.resize(image, tuple(lama_cnn_config["image_size"]))
        batch = (
            image.astype(lama_cnn_config["data_type"])
            / lama_cnn_config["normalization_divisor"]
        )[None, ...]

        results = {}
        for name, model in lama_cnn_models.items():
            probabilities = model(batch, training=False).numpy()[0]
            index = int(probabilities.argmax())
            results[name] = {
                "label": lama_cnn_labels[index],
                "confidence": float(probabilities[index]),
            }

        return results
    return classify_lama_cnn(path)[choice]

def joud_features(path, choice):
    classical = dict(cached_joblib_load(unpack("classical_models.joblib")))
    if choice.endswith("SVM"):
        classical.update(cached_joblib_load(JOUD/"joud_svm_with_probabilities.joblib"))
    keyname = choice.removeprefix("Joud ")
    gabor_filters = [
        cv2.getGaborKernel(
            (21, 21), 4.0, theta, wavelength, 0.5, 0, ktype=cv2.CV_32F
        )
        for theta in [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
        for wavelength in [4, 8, 16]
    ]
    def classify_with_features(image_path):
        gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Could not read image: {image_path}")
        gray = cv2.resize(gray, (128, 128))

        hog_features = hog(
            gray / 255.0,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
        )[None, :]
        hog_scaled = classical["hog_scaler"].transform(hog_features)

        gabor_image = gray.astype(np.float32) / 255.0
        gabor_features = []
        for kernel in gabor_filters:
            response = cv2.filter2D(gabor_image, cv2.CV_32F, kernel)
            gabor_features.extend([
                np.mean(response), np.std(response), np.mean(response ** 2)
            ])
        gabor_scaled = classical["gabor_scaler"].transform([gabor_features])

        results = {}

        for name, key, features in [
            ("HOG KNN", "hog_knn", hog_features),
            ("HOG SVM", "hog_svm", hog_scaled),
            ("Gabor KNN", "gabor_knn", gabor_scaled),
            ("Gabor SVM", "gabor_svm", gabor_scaled),
        ]:
            if name != keyname: continue
            model = classical[key]
            label = model.predict(features)[0]
            confidence = None
            if hasattr(model, "predict_proba"):
                class_index = np.flatnonzero(model.classes_ == label)[0]
                confidence = float(model.predict_proba(features)[0, class_index])
            results[name] = {"label": str(label), "confidence": confidence}

        for name, model, features in [
            ("HOG ANN", None, hog_scaled),
            ("Gabor ANN", None, gabor_scaled),
        ]:
            if name != keyname: continue
            model=cached_keras_load(unpack(name.split()[0].lower()+"_ann.keras"),compile=False)
            probabilities = model(features, training=False).numpy()[0]
            index = int(probabilities.argmax())
            label = classical["label_encoder"].inverse_transform([index])[0]
            results[name] = {
                "label": str(label),
                "confidence": float(probabilities[index]),
            }

        return results
    return classify_with_features(path)[keyname]

def handcrafted(path, choice):
    owner, method, kind = choice.split()
    if owner=="Joud":
        return joud_features(path,choice)
    labels=classes
    if owner=="Hoda":
        gray=prepare_gray(path)
        feats=(lbp_features if method=="LBP" else orb_features)(gray)
        x=cached_joblib_load(find(method+"_Scaler.joblib",HODA)).transform(feats)
        name=method+"_SVM_Probability.joblib" if kind=="SVM" else f"Final_Table_Results_{method}_{kind}"+("_Tuned" if kind=="KNN" else "")+".joblib"
        net=cached_joblib_load(find(name))
    else:
        import ast
        from skimage import exposure
        from tqdm.auto import tqdm
        notebook_path=find("جديد_اسايمنت1 (1).ipynb")
        with notebook_path.open(encoding="utf-8-sig") as file:
            notebook = json.load(file)

        with (lama_a1_dir / "assignment1_config.json").open(
            encoding="utf-8-sig"
        ) as file:
            lama_a1_config = json.load(file)

        lama_a1_labels = lama_a1_config["class_names"]
        lama_image_size = tuple(lama_a1_config["image_size"])

        # Find the original feature extraction functions.
        extractors = {}

        for cell in notebook["cells"]:
            if cell.get("cell_type") != "code":
                continue

            source = "".join(cell.get("source", []))
            try:
                parsed = ast.parse(source)
            except SyntaxError:
                continue

            for node in parsed.body:
                if not isinstance(node, ast.FunctionDef):
                    continue

                calls = {
                    call.func.id if isinstance(call.func, ast.Name) else call.func.attr
                    for call in ast.walk(node)
                    if isinstance(call, ast.Call)
                    and isinstance(call.func, (ast.Name, ast.Attribute))
                }

                if "hog" in calls and "hog" not in extractors:
                    extractors["hog"] = node
                if "detectAndCompute" in calls and "sift" not in extractors:
                    extractors["sift"] = node

        missing = [name for name in ("hog", "sift") if name not in extractors]
        if missing:
            raise ValueError(f"ما لقيت دالة استخراج كاملة لـ: {', '.join(missing)}")

        feature_namespace = {
            "cv2": cv2,
            "np": np,
            "hog": hog,
            "exposure": exposure,
            "tqdm": tqdm,
            "IMG_SIZE": lama_image_size,
            "IMAGE_SIZE": lama_image_size,
        }

        for node in extractors.values():
            definition = ast.Module(body=[node], type_ignores=[])
            exec(compile(definition, str(notebook_path), "exec"), feature_namespace)
        key=method.lower()
        labels=lama_a1_labels
        extract=feature_namespace[extractors[key].name]
        im=cv2.resize(cv2.imread(path),lama_image_size)
        x=cached_joblib_load(lama_a1_dir/(key+"_scaler.joblib")).transform(np.asarray(extract(im[None])).reshape(1,-1))
        if kind=="ANN":
            net=cached_keras_load(lama_a1_dir/(key+"_ann_es_model.keras"),compile=False)
            p=net(x,training=False).numpy()[0]
            return dict(label=labels[p.argmax()],confidence=float(p.max()))
        net=cached_joblib_load(find(key+"_svm_probability.joblib") if kind=="SVM" else lama_a1_dir/(key+"_knn_final.joblib"))
    label=net.predict(x)[0]
    prob=net.predict_proba(x)[0,list(net.classes_).index(label)]
    return dict(label=labels[int(label)] if isinstance(label,(int,np.integer)) else str(label),confidence=float(prob))