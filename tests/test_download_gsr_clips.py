import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_gsr_clips.py"
spec = importlib.util.spec_from_file_location("download_gsr_clips", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_clip_name():
    assert module.clip_name("SNGS-043/img1/000001.jpg") == "SNGS-043"
    assert module.clip_name("valid/SNGS-043/Labels-GameState.json") == "SNGS-043"
    assert module.clip_name("README.md") is None
