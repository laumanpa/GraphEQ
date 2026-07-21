"""Real-data inference: sliding-window detection on SDS archives.

The training and evaluation pipelines work with synthetic event files; this
package applies the trained model to continuous waveform streams from an
SDS archive.  Graph construction reuses ``grapheq.data.io.build_graph_from_arrays``
so training and inference see byte-identical graph representations.

Public entry point::

    from grapheq.inference import run_detection
    detections = run_detection(config)

Or use the script wrapper::

    python scripts/detect.py --config configs/detect.yaml
"""
from .model import load_model_for_inference
from .scan import scan, infer_graphs, merge_detections
from .graph import build_inference_graph, knn_stations, is_trace_ok
from .io import read_inventory_meta, load_window_streams, parse_time
from .catalog import load_catalog, compare_to_catalogs
from .pickstack import (
    scan_and_stack, stack_station_traces, extract_picks, associate_picks,
    detect_events,
)
from .physics import classify_event

__all__ = [
    "load_model_for_inference",
    "scan", "infer_graphs", "merge_detections",
    "build_inference_graph", "knn_stations", "is_trace_ok",
    "read_inventory_meta", "load_window_streams", "parse_time",
    "load_catalog", "compare_to_catalogs",
    "scan_and_stack", "stack_station_traces", "extract_picks",
    "associate_picks", "detect_events", "classify_event",
]
