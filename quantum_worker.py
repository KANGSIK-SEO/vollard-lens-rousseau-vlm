from __future__ import annotations

import io
import json
import signal
import sys

from PIL import Image

import real_quantum


def stop(signum, frame):
    if real_quantum._ACTIVE_JOB is not None:
        real_quantum._cancel(real_quantum._ACTIVE_JOB)
    raise SystemExit(124)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop)
    timeout = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0
    image = Image.open(io.BytesIO(sys.stdin.buffer.read())).convert("RGB")
    result = real_quantum._run_impl(image, timeout)
    sys.stdout.write(json.dumps(result, ensure_ascii=False))
