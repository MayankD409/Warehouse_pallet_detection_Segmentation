"""Shared test setup.

The ROS 2 node imports rclpy, sensor_msgs and cv_bridge, which exist only inside a
ROS install. The `make_node` fixture puts small stand-ins for them in sys.modules, so
the node's own logic (model loading, mask drawing) runs on any machine with the pip
requirements installed.
"""

import atexit
import importlib
import os
import shutil
import sys
import tempfile
import types
from pathlib import Path
from typing import ClassVar

import pytest

# Keep ultralytics off the network and out of the user's settings folder. This has to
# happen before anything imports ultralytics.
_ULTRALYTICS_CONFIG_DIR = tempfile.mkdtemp(prefix="ultralytics-config-")
atexit.register(shutil.rmtree, _ULTRALYTICS_CONFIG_DIR, ignore_errors=True)
os.environ.setdefault("YOLO_CONFIG_DIR", _ULTRALYTICS_CONFIG_DIR)
os.environ.setdefault("YOLO_OFFLINE", "1")
os.environ.setdefault("YOLO_VERBOSE", "False")

REPO_ROOT = Path(__file__).resolve().parents[1]


class _Parameter:
    def __init__(self, value):
        self.value = value


class _Logger:
    def __init__(self):
        self.records = []

    def _record(self, level, message):
        self.records.append((level, message))

    def debug(self, message):
        self._record("debug", message)

    def info(self, message):
        self._record("info", message)

    def warn(self, message):
        self._record("warn", message)

    def warning(self, message):
        self._record("warning", message)

    def error(self, message):
        self._record("error", message)


class FakeNode:
    """Just enough of rclpy.node.Node for PalletInferenceNode."""

    parameter_overrides: ClassVar[dict] = {}  # set per test by make_node

    def __init__(self, name):
        self.name = name
        self._parameters = {}
        self._logger = _Logger()

    def declare_parameter(self, name, default):
        self._parameters[name] = _Parameter(self.parameter_overrides.get(name, default))

    def get_parameter(self, name):
        return self._parameters[name]

    def get_logger(self):
        return self._logger

    def create_publisher(self, *args, **kwargs):
        return types.SimpleNamespace(publish=lambda message: None)

    def create_subscription(self, *args, **kwargs):
        return object()


def _fake_ros_modules():
    rclpy = types.ModuleType("rclpy")
    rclpy.init = rclpy.spin = rclpy.shutdown = lambda *args, **kwargs: None

    rclpy_node = types.ModuleType("rclpy.node")
    rclpy_node.Node = FakeNode

    rclpy_qos = types.ModuleType("rclpy.qos")
    rclpy_qos.QoSProfile = lambda **kwargs: kwargs
    rclpy_qos.QoSReliabilityPolicy = types.SimpleNamespace(BEST_EFFORT="best_effort")
    rclpy_qos.QoSHistoryPolicy = types.SimpleNamespace(KEEP_LAST="keep_last")
    rclpy_qos.QoSDurabilityPolicy = types.SimpleNamespace(VOLATILE="volatile")

    sensor_msgs = types.ModuleType("sensor_msgs")
    sensor_msgs_msg = types.ModuleType("sensor_msgs.msg")
    sensor_msgs_msg.Image = sensor_msgs_msg.CameraInfo = object
    sensor_msgs.msg = sensor_msgs_msg

    cv_bridge = types.ModuleType("cv_bridge")
    cv_bridge.CvBridge = object

    return {
        "rclpy": rclpy,
        "rclpy.node": rclpy_node,
        "rclpy.qos": rclpy_qos,
        "sensor_msgs": sensor_msgs,
        "sensor_msgs.msg": sensor_msgs_msg,
        "cv_bridge": cv_bridge,
    }


@pytest.fixture
def node_module(monkeypatch):
    """Import pallet_inference_node against stand-in ROS modules."""
    pytest.importorskip("ultralytics")
    for name, module in _fake_ros_modules().items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, "pallet_inference_node", raising=False)
    return importlib.import_module("pallet_inference_node")


@pytest.fixture
def make_node(node_module, monkeypatch):
    """Build a PalletInferenceNode with the given ROS parameter values."""

    def _make(**parameters):
        monkeypatch.setattr(FakeNode, "parameter_overrides", parameters)
        return node_module.PalletInferenceNode()

    return _make


@pytest.fixture(scope="session")
def tiny_weights_dir(tmp_path_factory):
    """Untrained YOLO11n detect and segment weights, saved as detect/best.pt and segment/best.pt.

    Built from the model configs that ship with ultralytics, so no download is needed.
    """
    ultralytics = pytest.importorskip("ultralytics")
    root = tmp_path_factory.mktemp("tiny_weights")
    for kind, config in (("detect", "yolo11n.yaml"), ("segment", "yolo11n-seg.yaml")):
        (root / kind).mkdir()
        model = ultralytics.YOLO(config)
        # A trained checkpoint stores its training arguments, task included. Ultralytics 8.3
        # reads the task from there and assumes "detect" without it.
        model.ckpt = {**model.ckpt, "train_args": {"task": kind}}
        model.save(str(root / kind / "best.pt"))
    return root


@pytest.fixture
def tiny_weights(tiny_weights_dir, tmp_path):
    """A private copy of the tiny weights, since ONNX export writes next to them."""
    copy = tmp_path / "trained_models" / "unoptimized"
    shutil.copytree(tiny_weights_dir, copy)
    return {"detect": copy / "detect" / "best.pt", "segment": copy / "segment" / "best.pt"}
