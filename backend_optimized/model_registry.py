from threading import RLock
from time import perf_counter


class ModelRegistry:

    def __init__(self):

        self._models = {}
        self._load_times = {}
        self._load_counts = {}
        self._lock = RLock()


    def get(self, key, loader):

        with self._lock:

            if key not in self._models:

                start = perf_counter()

                model = loader()

                self._models[key] = model

                self._load_times[key] = round(
                    (perf_counter() - start) * 1000,
                    2
                )

                self._load_counts[key] = (
                    self._load_counts.get(key, 0) + 1
                )

            return self._models[key]


    def contains(self, key):

        with self._lock:
            return key in self._models


    def stats(self):

        with self._lock:

            return {
                "cached_objects": len(self._models),
                "load_times_ms": dict(self._load_times),
                "load_counts": dict(self._load_counts)
            }


    def keys(self):

        with self._lock:
            return list(self._models.keys())


REGISTRY = ModelRegistry()