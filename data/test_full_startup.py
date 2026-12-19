
import os
import sys
import json
import psutil

os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

sys.path.insert(0, sys.argv[1])

import road_engine

from startup import initialize_models
from model_registry import REGISTRY

image_path = sys.argv[2]

test_models = [
    model
    for models in road_engine.TASKS.values()
    for model in models
]

assert len(test_models) == 43


# Initialize selected models before inspection

report = initialize_models(
    image_path,
    models=test_models
)

print("\n=== Startup Summary ===")
print("Requested:", report["requested_models"])
print("Ready:", report["ready_models"])
print("Startup time:", report["startup_seconds"], "seconds")
print("Errors:", report["errors"])

if report["errors"]:
    sys.exit(1)


import torch

if torch.cuda.is_available():
    free_gpu, total_gpu = torch.cuda.mem_get_info()

    print(
        "GPU memory available after startup:",
        round(free_gpu / 1024**3, 2),
        "GB"
    )

before = REGISTRY.stats()


# Run inspection using preloaded models

print("\n=== Inspection After Startup ===")

result = road_engine.analyze(
    image_path,
    models=test_models
)

after = REGISTRY.stats()

cache_reused = (
    before["load_counts"] == after["load_counts"]
)

print("Inspection time:", result["analysis_ms"], "ms")
print("Inspection errors:", result["errors"])
print("Cached objects:", after["cached_objects"])
print("No additional model loading:", cache_reused)

print("\n=== Memory Status ===")

print(
    "Available RAM:",
    round(psutil.virtual_memory().available / 1024**3, 2),
    "GB"
)

if not result["errors"] and cache_reused:
    print("\n✅ Startup loading test passed")
else:
    print("\n❌ Startup loading requires review")
    sys.exit(1)
