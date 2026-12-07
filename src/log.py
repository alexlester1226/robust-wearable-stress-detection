"""Timestamped logging and error capture shared by all run scripts.

Every line goes to stdout (each step's log file under results/<run>/logs/). A failure
in one model or condition is logged with its traceback and the run moves on;
the script exits non-zero at the end so run_all.sh marks the step FAILED.
"""
import sys
import time
import traceback
from datetime import datetime


def log(msg=""):
    print(f"[{datetime.now():%m-%d %H:%M:%S}] {msg}", flush=True)


def fmt_metrics(r):
    return (f"macroF1={r['macro_f1']:.3f} acc={r['acc']:.3f} "
            f"FNR={r['fnr']:.3f} FPR={r['fpr']:.3f}")


def fmt_time(seconds):
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"


class Progress:
    """Counts finished items and estimates the time left."""

    def __init__(self, total):
        self.total, self.done, self.t0 = total, 0, time.time()

    def step(self):
        self.done += 1
        elapsed = time.time() - self.t0
        eta = elapsed / self.done * (self.total - self.done)
        return f"[{self.done}/{self.total}, elapsed {fmt_time(elapsed)}, ETA {fmt_time(eta)}]"


class Failures:
    """Collects errors so one failing model doesn't stop the others."""

    def __init__(self):
        self.items = []

    def record(self, context):
        self.items.append(context)
        log(f"ERROR in {context} (continuing with the next item):")
        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()

    def finish(self):
        if self.items:
            log(f"FINISHED WITH {len(self.items)} ERROR(S):")
            for c in self.items:
                log(f"  - {c}")
            sys.exit(1)
        log("Finished with no errors.")
