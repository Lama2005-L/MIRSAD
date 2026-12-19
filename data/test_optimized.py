
import os
import sys
import json
import math
from pathlib import Path

os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

sys.path.insert(0, sys.argv[1])

import road_engine
from model_registry import REGISTRY

baseline_path = Path(sys.argv[2])

baseline = json.loads(
    baseline_path.read_text(encoding="utf-8")
)

models = baseline["selected_models"]
image = baseline["image"]

print("=== Backend Verification ===")
print("Engine:", road_engine.__file__)

# First inspection

print("\n=== First Inspection ===")

first = road_engine.analyze(
    image,
    models=models
)

first_stats = REGISTRY.stats()

print("Time:", first["analysis_ms"], "ms")
print("Errors:", first["errors"])
print("Cached objects:", first_stats["cached_objects"])

# Second inspection

print("\n=== Second Inspection ===")

second = road_engine.analyze(
    image,
    models=models
)

second_stats = REGISTRY.stats()

print("Time:", second["analysis_ms"], "ms")
print("Errors:", second["errors"])
print("Cached objects:", second_stats["cached_objects"])

# Compare predictions

print("\n=== Prediction Comparison ===")

all_match = not first["errors"] and not second["errors"]

for task in ["damage_type", "damage_severity"]:

    for model, original in baseline[task].items():

        result1 = first[task].get(model)
        result2 = second[task].get(model)

        if result1 is None or result2 is None:

            print("❌ Missing result:", model)
            all_match = False
            continue

        label_match = (
            original["label"]
            == result1["label"]
            == result2["label"]
        )

        confidence_match = all(
            math.isclose(
                original["confidence"],
                result["confidence"],
                rel_tol=1e-5,
                abs_tol=1e-5
            )
            for result in [result1, result2]
        )

        passed = label_match and confidence_match

        all_match = all_match and passed

        print("\nModel:", model)
        print("Original:", original)
        print("Optimized first:", result1)
        print("Optimized second:", result2)
        print("Label match:", label_match)
        print("Confidence match:", confidence_match)
        print("Passed:", passed)

# Verify cached objects were reused

cache_reused = (
    first_stats["load_counts"]
    == second_stats["load_counts"]
    and first_stats["cached_objects"] > 0
)

print("\n=== Final Verification ===")
print("Predictions match:", all_match)
print("Cache reused:", cache_reused)

print("First inspection:", first["analysis_ms"], "ms")
print("Second inspection:", second["analysis_ms"], "ms")

if all_match and cache_reused:
    print("✅ Optimization test passed")
else:
    print("❌ Optimization requires review")
    sys.exit(1)
