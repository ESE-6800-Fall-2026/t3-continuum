import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path

from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest


def main() -> None:
    parser = argparse.ArgumentParser(description="Record vLLM per-request queue spans over OTLP HTTP.")
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=4318)
    args = parser.parse_args()

    class Receiver(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/v1/traces":
                self.send_error(404)
                return
            export = ExportTraceServiceRequest.FromString(
                self.rfile.read(int(self.headers["Content-Length"]))
            )
            with args.output.open("a") as output:
                for resource in export.resource_spans:
                    for scope in resource.scope_spans:
                        for span in scope.spans:
                            fields = {a.key: a.value for a in span.attributes}
                            request_id = fields.get("gen_ai.request.id")
                            queue = fields.get("gen_ai.latency.time_in_queue")
                            if request_id and queue is not None:
                                output.write(json.dumps({
                                    "request_id": request_id.string_value,
                                    "queue_seconds": queue.double_value,
                                }) + "\n")
            self.send_response(200)
            self.send_header("Content-Type", "application/x-protobuf")
            self.send_header("Content-Length", "0")
            self.end_headers()

    HTTPServer(("127.0.0.1", args.port), Receiver).serve_forever()


if __name__ == "__main__":
    main()
