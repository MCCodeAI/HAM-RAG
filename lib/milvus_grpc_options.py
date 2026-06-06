"""
gRPC channel options for Milvus Lite (local .db) connections.

PyMilvus defaults (see pymilvus.client.grpc_handler.GrpcHandler._setup_grpc_channel):
keepalive every 10s with permit_without_calls=True. Milvus Lite's embedded server
often responds with GOAWAY ENHANCE_YOUR_CALM / too_many_pings.

Pass ``grpc_options=MILVUS_LITE_GRPC_OPTIONS`` to every ``MilvusClient(...)`` that
targets a local SQLite-backed database.
"""

from typing import Any, Dict

# Integer 0: do not send keepalive PINGs when there are no RPCs in flight.
_PERMIT_WITHOUT_CALLS: int = 0

MILVUS_LITE_GRPC_OPTIONS: Dict[str, Any] = {
    "grpc.keepalive_time_ms": 600_000,
    "grpc.keepalive_timeout_ms": 20_000,
    "grpc.keepalive_permit_without_calls": _PERMIT_WITHOUT_CALLS,
}
