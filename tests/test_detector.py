"""Tests for the 2D detector, its postprocessing, ONNX export and metrics."""
import numpy as np
import onnx
import pytest
import torch

from pose6d import backends, detection_metrics, detector

SIZE = (64, 96)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return detector.Detector().eval()


@pytest.fixture(scope="module")
def exported(model, tmp_path_factory):
    path = tmp_path_factory.mktemp("onnx") / "detector.onnx"
    return detector.export_onnx(model, path, *SIZE)


def image(seed=0):
    rng = np.random.default_rng(seed)
    return detector.preprocess(rng.integers(0, 256, (*SIZE, 3), np.uint8))


def test_output_shapes_and_positive_distances(model):
    with torch.inference_mode():
        heatmap, distances = model(torch.from_numpy(image()))
    cells = (SIZE[0] // detector.STRIDE, SIZE[1] // detector.STRIDE)
    assert heatmap.shape == (1, detector.NUM_CLASSES, *cells)
    assert distances.shape == (1, 4, *cells)
    assert (distances > 0).all()


def test_decode_recovers_boxes():
    heatmap = np.full((4, 16, 24), -10.0, np.float32)
    distances = np.ones((4, 16, 24), np.float32)
    heatmap[2, 5, 7] = 3.0
    heatmap[2, 5, 8] = 2.0  # neighbor of the peak, not a peak itself
    heatmap[0, 10, 15] = 1.0
    distances[:, 5, 7] = (2, 1, 3, 2)
    boxes, scores, classes = detector.decode(heatmap, distances, score_threshold=0.5)
    assert classes.tolist() == [3, 1]
    assert scores[0] > scores[1]
    np.testing.assert_allclose(boxes[0], [22, 18, 42, 30])


def test_decode_clips_and_returns_empty():
    heatmap = np.full((4, 16, 24), -10.0, np.float32)
    distances = np.full((4, 16, 24), 100, np.float32)
    assert len(detector.decode(heatmap, distances, 0.5)[0]) == 0
    heatmap[1, 0, 0] = 5
    boxes, _, _ = detector.decode(heatmap, distances, 0.5)
    np.testing.assert_allclose(boxes, [[0, 0, 96, 64]])


def test_nms_removes_overlaps():
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [20, 20, 30, 30]], float)
    keep = detector.nms(boxes, np.array([0.8, 0.9, 0.7]), 0.5)
    assert keep.tolist() == [1, 2]


def test_onnx_graph_is_static_opset_17(exported):
    graph = onnx.load(exported)
    onnx.checker.check_model(graph)
    assert [o.version for o in graph.opset_import if o.domain == ""] == [17]
    for value in [*graph.graph.input, *graph.graph.output]:
        assert all(d.HasField("dim_value") for d in value.type.tensor_type.shape.dim)
    operators = {node.op_type for node in graph.graph.node}
    assert not operators & {"NonMaxSuppression", "Shape", "If", "Loop"}
    assert all(node.domain == "" for node in graph.graph.node)


def test_onnx_runtime_matches_pytorch(model, exported):
    x = image(1)
    run = backends.ort_runner(backends.ort_session(exported, backends.CPU))
    with torch.inference_mode():
        expected = model(torch.from_numpy(x))
    for got, want in zip(run(x), expected):
        np.testing.assert_allclose(got, want.numpy(), atol=1e-3)


def record(objects=(), distractors=(), ignored=()):
    return {"objects": [{"name": "l_bracket", "class_id": 1, "bbox": list(b)} for b in objects],
            "distractors": [{"name": "box", "bbox": list(b)} for b in distractors],
            "ignored": [{"name": "l_bracket", "bbox": list(b)} for b in ignored]}


def detections(*entries):
    boxes = np.array([e[0] for e in entries], np.float32).reshape(-1, 4)
    return (boxes, np.array([e[1] for e in entries]),
            np.array([e[2] for e in entries], int))


def test_average_precision():
    assert detection_metrics.average_precision(np.array([0.9, 0.8]),
                                               np.array([True, True]), 2) == 1.0
    # One of two objects found after one false positive: precision 0.5 up to recall 0.5.
    value = detection_metrics.average_precision(np.array([0.9, 0.8]),
                                                np.array([False, True]), 2)
    assert value == pytest.approx(0.5 * 51 / 101)


def test_evaluation_counts_duplicates_and_ignores_occluded():
    truth = [record(objects=[(0, 0, 9, 9)], ignored=[(50, 50, 59, 59)])]
    found = [detections(([0, 0, 10, 10], 0.9, 1), ([0, 0, 10, 9], 0.8, 1),
                        ([50, 50, 60, 60], 0.7, 1))]
    result = detection_metrics.precision_recall(found, truth, 0.5)
    assert (result["true_positives"], result["false_positives"],
            result["false_negatives"]) == (1, 1, 0)
    scores = detection_metrics.evaluate_ap(found, truth)
    assert scores["per_class"]["l_bracket"]["ap50"] == 1.0
    assert scores["map50"] == 1.0  # classes without ground truth are excluded


def test_ap_drops_at_strict_iou():
    truth = [record(objects=[(0, 0, 9, 9)])]
    found = [detections(([0, 0, 10, 8], 0.9, 1))]  # IoU 0.8
    values = detection_metrics.evaluate_ap(found, truth)["per_class"]["l_bracket"]
    assert values["ap50"] == 1.0
    assert values["ap50_95"] == pytest.approx(0.7)


def test_distractor_false_positives():
    truth = [record(objects=[(0, 0, 9, 9)], distractors=[(20, 20, 29, 29), (60, 0, 69, 9)])]
    found = [detections(([0, 0, 10, 10], 0.9, 1), ([20, 20, 30, 30], 0.8, 2),
                        ([60, 0, 70, 10], 0.1, 2))]
    result = detection_metrics.distractor_false_positives(found, truth, 0.5)
    assert result["false_positive_detections"] == 1
    assert result["fooled_distractors"] == 1
    assert result["rate_per_distractor"] == 0.5


def test_best_threshold_separates_true_and_false():
    truth = [record(objects=[(0, 0, 9, 9)])]
    found = [detections(([0, 0, 10, 10], 0.8, 1), ([30, 30, 40, 40], 0.2, 1))]
    threshold = detection_metrics.best_threshold(found, truth)
    assert 0.2 < threshold <= 0.8
