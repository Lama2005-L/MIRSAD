
import sys
import json
import numpy as np
from pathlib import Path

sys.path.insert(0, sys.argv[1])

import road_engine

image_path = sys.argv[2]
output_dir = Path(sys.argv[3])

output_dir.mkdir(parents=True, exist_ok=True)

models = [
    model
    for group in road_engine.TASKS.values()
    for model in group
]

assert len(models) == 43

print("Engine:", road_engine.__file__, flush=True)

results = {}
errors = {}

for index, model in enumerate(models, 1):

    output = road_engine.analyze(
        image_path,
        models=[model]
    )

    if output["errors"]:

        errors.update(output["errors"])

        print(
            f"[{index}/43] {model}: FAILED",
            flush=True
        )

        continue

    found = False

    for task in road_engine.TASKS:

        if model not in output[task]:
            continue

        value = output[task][model]

        if task == "segmentation":

            filename = f"mask_{index}.npy"

            np.save(
                output_dir / filename,
                value,
                allow_pickle=False
            )

            results[model] = {
                "task": task,
                "mask_file": filename
            }

        else:

            if isinstance(value, dict):

                value = {
                    key: val
                    for key, val in value.items()
                    if key != "inference_ms"
                }

            results[model] = {
                "task": task,
                "prediction": value
            }

        found = True
        break

    if not found:
        errors[model] = "Missing prediction"

    print(
        f"[{index}/43] {model}: "
        + ("OK" if found else "FAILED"),
        flush=True
    )

report = {
    "results": results,
    "errors": errors
}

(output_dir / "predictions.json").write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

print("Completed:", len(results))
print("Errors:", errors)
