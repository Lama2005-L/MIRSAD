import gc
import psutil

from time import perf_counter

import road_engine
from model_registry import REGISTRY


def initialize_models(image_path, models=None):

    if models is None:
        models = [
            model
            for group in road_engine.TASKS.values()
            for model in group
        ]

    models = list(dict.fromkeys(models))

    start = perf_counter()

    loaded = []
    errors = {}

    print("=== MIRSAD Model Initialization ===", flush=True)
    print("Total models:", len(models), flush=True)

    for index, model in enumerate(models, start=1):

        available_ram = (
            psutil.virtual_memory().available
            / (1024 ** 3)
        )

        # Safety limit to reduce risk of memory exhaustion
        if available_ram < 1.5:

            print(
                "Initialization stopped: insufficient RAM.",
                flush=True
            )

            for remaining in models[index - 1:]:
                errors[remaining] = "Initialization skipped: low RAM"

            break

        print(
            f"[{index}/{len(models)}] {model}",
            flush=True
        )

        try:

            result = road_engine.analyze(
                str(image_path),
                models=[model]
            )

            if result["errors"]:

                errors[model] = result["errors"]

                print("  Failed", flush=True)

            else:

                loaded.append(model)

                print("  Ready", flush=True)

        except Exception as error:

            errors[model] = str(error)

            print(
                f"  Failed: {error}",
                flush=True
            )

        gc.collect()

        print(
            "  Cached objects:",
            REGISTRY.stats()["cached_objects"],
            flush=True
        )

        print(
            "  Available RAM:",
            round(
                psutil.virtual_memory().available
                / (1024 ** 3),
                2
            ),
            "GB",
            flush=True
        )

    elapsed = round(perf_counter() - start, 2)

    report = {
        "requested_models": len(models),
        "ready_models": len(loaded),
        "loaded": loaded,
        "errors": errors,
        "startup_seconds": elapsed,
        "registry": REGISTRY.stats()
    }

    return report