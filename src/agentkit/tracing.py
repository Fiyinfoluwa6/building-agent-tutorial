"""Minimal tracer writing one JSON line per span. Same shape as OpenTelemetry spans, so swapping is easy."""
import json
import time
import uuid
from contextlib import contextmanager


class Tracer:
    def __init__(self, path: str | None = "traces.jsonl", trace_id: str | None = None):
        self.path, self.trace_id = path, trace_id or uuid.uuid4().hex[:16]
        self.spans: list[dict] = []

    @contextmanager
    def span(self, name: str, **attrs):
        record = {"trace_id": self.trace_id, "span_id": uuid.uuid4().hex[:8], "name": name, **attrs}
        t0 = time.perf_counter()
        try:
            yield record
        except Exception as e:
            record["error"] = repr(e)
            raise
        finally:
            record["duration_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            self.spans.append(record)
            if self.path:
                with open(self.path, "a") as f:
                    f.write(json.dumps(record, default=str) + "\n")
