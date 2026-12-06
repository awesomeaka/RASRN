import json
import os
import time
from pathlib import Path


class TimeProfile:
    def __init__(self):
        self.enabled = bool(os.environ.get("TIME_COMP_PROFILE_PATH"))
        self.path = os.environ.get("TIME_COMP_PROFILE_PATH", "")
        self.train_time_s = 0.0
        self.validation_time_s = 0.0
        self.testing_time_s = 0.0

    def now(self):
        if not self.enabled:
            return 0.0
        return time.perf_counter()

    def add_train(self, start):
        if self.enabled:
            self.train_time_s += time.perf_counter() - start

    def add_validation(self, start):
        if self.enabled:
            self.validation_time_s += time.perf_counter() - start

    def add_testing(self, start):
        if self.enabled:
            self.testing_time_s += time.perf_counter() - start

    def write(self, extra=None):
        if not self.enabled:
            return
        payload = {
            "training_time_s": self.train_time_s,
            "validation_time_s": self.validation_time_s,
            "testing_time_s": self.testing_time_s,
            "timing_mode": "internal_train_validation_test_split",
        }
        if extra:
            payload.update(extra)
        path = Path(self.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
