import os
import sys
import json
import uuid
import threading

from pathlib import Path
from tempfile import TemporaryDirectory

from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    send_from_directory,
    abort
)

from PIL import Image, UnidentifiedImageError


# ===================================
# Application Configuration
# ===================================

BASE_DIR = Path(__file__).resolve().parent

BACKEND_DIR = BASE_DIR / "backend_optimized"

TEAM_DIR = Path(
    "/content/drive/MyDrive/Road Damage - Team Workspace"
)

os.environ["ROAD_TEAM_DIR"] = str(TEAM_DIR)
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

sys.path.insert(0, str(BACKEND_DIR))

import road_engine

from startup import initialize_models
from model_registry import REGISTRY


app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static")
)

app.config["MAX_CONTENT_LENGTH"] = 11 * 1024 * 1024

# Enable automatic HTML template updates
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.jinja_env.auto_reload = True


MAX_IMAGE_SIZE = 10 * 1024 * 1024
MAX_PIXELS = 16000000

RESULTS_DIR = BASE_DIR / "data" / "results"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

INSPECTION_LOCK = threading.Lock()

STARTUP_REPORT = None

VALID_MODELS = {
    model
    for group in road_engine.TASKS.values()
    for model in group
}


# ===================================
# Website Pages
# ===================================

@app.route("/")
def home():

    return render_template("index.html")


@app.route("/inspect")
def inspect():

    return render_template("inspect.html")


@app.route("/results")
def results():

    if (BASE_DIR / "templates/results.html").exists():

        return render_template("results.html")

    return "Inspection completed. Results dashboard coming soon."


@app.route("/about")
def about():

    if (BASE_DIR / "templates/about.html").exists():

        return render_template("about.html")

    return "About page - Coming soon"


# ===================================
# Application Status
# ===================================

@app.route("/api/status")
def status():

    return jsonify({

        "ready": (
            STARTUP_REPORT is not None
            and STARTUP_REPORT["ready_models"]
            == len(VALID_MODELS)
        ),

        "available_models": len(VALID_MODELS),

        "initialized_models": (
            STARTUP_REPORT["ready_models"]
            if STARTUP_REPORT else 0
        ),

        "startup_seconds": (
            STARTUP_REPORT["startup_seconds"]
            if STARTUP_REPORT else None
        ),

        "cached_objects":
            REGISTRY.stats()["cached_objects"]

    })


# ===================================
# Upload Error Handling
# ===================================

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({

        "success": False,

        "error":
            "The uploaded image must not exceed 10 MB."

    }), 413


# ===================================
# Inspection API
# ===================================

@app.route("/api/inspect", methods=["POST"])
def run_inspection():

    # Ensure startup initialization completed

    if (
        STARTUP_REPORT is None
        or STARTUP_REPORT["ready_models"]
        != len(VALID_MODELS)
    ):

        return jsonify({
            "success": False,
            "error": "The inspection engine is not ready."
        }), 503


    # Validate uploaded image

    uploaded_image = request.files.get("image")

    if uploaded_image is None:

        return jsonify({
            "success": False,
            "error": "Please upload a road image."
        }), 400


    # Validate model selection

    try:

        models = json.loads(
            request.form.get("models", "[]")
        )

        if (
            not isinstance(models, list)
            or not models
            or not all(
                isinstance(model, str)
                and model in VALID_MODELS
                for model in models
            )
        ):

            raise ValueError("Invalid models")

        models = list(dict.fromkeys(models))

    except (ValueError, TypeError):

        return jsonify({
            "success": False,
            "error": "Please select valid inspection models."
        }), 400


    image_bytes = uploaded_image.read(
        MAX_IMAGE_SIZE + 1
    )

    if not image_bytes:

        return jsonify({
            "success": False,
            "error": "The uploaded image is empty."
        }), 400


    if len(image_bytes) > MAX_IMAGE_SIZE:

        return jsonify({
            "success": False,
            "error": "Image size must not exceed 10 MB."
        }), 400


    # Prevent concurrent heavy inspections

    if not INSPECTION_LOCK.acquire(blocking=False):

        return jsonify({
            "success": False,
            "error": "Another inspection is running. Please try again."
        }), 429


    try:

        with TemporaryDirectory() as temp_dir:

            image_path = Path(temp_dir) / "input_image"

            image_path.write_bytes(image_bytes)


            # Validate actual image format and resolution

            try:

                with Image.open(image_path) as image:

                    if image.format not in ("JPEG", "PNG"):

                        raise ValueError(
                            "Please upload a JPEG or PNG image."
                        )

                    if image.width * image.height > MAX_PIXELS:

                        raise ValueError(
                            "Image resolution must not exceed 16 megapixels."
                        )

                    image.verify()

            except ValueError as error:

                return jsonify({
                    "success": False,
                    "error": str(error)
                }), 400

            except (
                UnidentifiedImageError,
                OSError,
                Image.DecompressionBombError
            ):

                return jsonify({
                    "success": False,
                    "error": "Invalid or unreadable image."
                }), 400


            # Record loading statistics

            before = REGISTRY.stats()


            # Run preloaded models

            analysis = road_engine.analyze(
                str(image_path),
                models=models
            )


            after = REGISTRY.stats()

            cache_reused = (
                before["load_counts"]
                == after["load_counts"]
            )


            # Verify successful predictions

            successful_models = sum(
                len(analysis.get(task, {}))
                for task in road_engine.TASKS
            )

            if successful_models == 0:

                app.logger.error(
                    "Model errors: %s",
                    analysis.get("errors", {})
                )

                return jsonify({
                    "success": False,
                    "error": "No selected model completed successfully."
                }), 500


            # Create unique result directory

            result_id = uuid.uuid4().hex

            result_folder = RESULTS_DIR / result_id

            result_folder.mkdir(exist_ok=False)


            # Save original and visual results

            visual_panels = []

            for index, (title, image) in enumerate(
                road_engine.panels(analysis)
            ):

                filename = f"panel_{index}.png"

                image.save(result_folder / filename)

                visual_panels.append({

                    "title": title,

                    "filename": filename,

                    "url":
                        f"/api/results/{result_id}/images/{filename}"

                })


            # Classification and fusion predictions

            predictions = {}

            for task in [
                "damage_type",
                "damage_severity",
                "fusion"
            ]:

                predictions[task] = analysis.get(
                    task, {}
                )


            # Object detection results

            detection_results = {}

            for model, boxes in analysis.get(
                "detection", {}
            ).items():

                detection_results[model] = [

                    {
                        "label": str(box["label"]),

                        "confidence": float(
                            box["confidence"]
                        ),

                        "box": [
                            float(value)
                            for value in box["box"]
                        ]
                    }

                    for box in boxes
                ]


            # Segmentation results

            segmentation_results = {}

            for index, (model, mask) in enumerate(
                analysis.get("segmentation", {}).items()
            ):

                mask_filename = f"mask_{index}.png"

                Image.fromarray(
                    mask.astype("uint8")
                ).save(result_folder / mask_filename)

                segmentation_results[model] = {

                    "damage_percentage": float(
                        (mask > 0).mean() * 100
                    ),

                    "mask_url":
                        f"/api/results/{result_id}/images/{mask_filename}"

                }


            # Save complete inspection data

            result_data = {

                "result_id": result_id,

                "selected_models": models,

                "successful_models": successful_models,

                "predictions": predictions,

                "detection": detection_results,

                "segmentation": segmentation_results,

                "panels": visual_panels,

                "timings_ms": analysis.get(
                    "timings_ms", {}
                ),

                "analysis_ms": analysis.get(
                    "analysis_ms", 0
                ),

                "cache_reused": cache_reused,

                "errors": {

                    model: "Model inference failed."

                    for model in analysis.get(
                        "errors", {}
                    )
                }

            }


            (result_folder / "results.json").write_text(

                json.dumps(
                    result_data,
                    indent=4,
                    ensure_ascii=False
                ),

                encoding="utf-8"

            )


            if analysis.get("errors"):

                app.logger.warning(
                    "Partial model errors: %s",
                    analysis["errors"]
                )


            return jsonify({

                "success": True,

                "result_id": result_id,

                "successful_models": successful_models,

                "cache_reused": cache_reused

            })


    except Exception:

        app.logger.exception("Inspection failed")

        return jsonify({
            "success": False,
            "error": "An error occurred during inspection."
        }), 500


    finally:

        INSPECTION_LOCK.release()


# ===================================
# Result Retrieval API
# ===================================

def valid_result_id(result_id):

    return (
        len(result_id) == 32

        and all(
            char in "0123456789abcdef"
            for char in result_id
        )
    )


@app.route("/api/results/<result_id>")
def get_results(result_id):

    if not valid_result_id(result_id):

        abort(404)

    result_file = (
        RESULTS_DIR / result_id / "results.json"
    )

    if not result_file.exists():

        return jsonify({
            "success": False,
            "error": "Inspection results not found."
        }), 404

    return jsonify(
        json.loads(
            result_file.read_text(
                encoding="utf-8"
            )
        )
    )


@app.route("/api/results/<result_id>/images/<filename>")
def get_result_image(result_id, filename):

    if not valid_result_id(result_id):

        abort(404)

    if not filename.endswith(".png"):

        abort(404)

    return send_from_directory(

        RESULTS_DIR / result_id,

        filename

    )


# ===================================
# Startup Model Initialization
# ===================================

if __name__ == "__main__":

    print(
        "Starting MIRSAD Inspection Engine...",
        flush=True
    )

    STARTUP_REPORT = initialize_models(
        str(TEAM_DIR / "images.jpeg")
    )

    print(
        "Initialized models:",
        STARTUP_REPORT["ready_models"],
        "/",
        len(VALID_MODELS),
        flush=True
    )

    if (
        STARTUP_REPORT["ready_models"]
        != len(VALID_MODELS)
    ):

        print(
            "Startup errors:",
            STARTUP_REPORT["errors"],
            flush=True
        )

        raise RuntimeError(
            "Model initialization incomplete."
        )

    print(
        "MIRSAD engine is ready.",
        flush=True
    )

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        use_reloader=False
    )