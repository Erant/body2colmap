"""SplatRenderer(extra_args=...): verbatim flags reach the binary, after every other."""

import json
import stat
import sys

import numpy as np
import pytest

from body2colmap.camera import Camera
from body2colmap.splat_renderer import SplatRenderer

FAKE = """#!{python}
import json, os, sys
import cv2, numpy as np
args = sys.argv[1:]
cams = json.load(open(args[args.index("--cameras") + 1]))
out = args[args.index("--output-dir") + 1]
os.makedirs(out, exist_ok=True)
for c in cams["cameras"]:
    cv2.imwrite(os.path.join(out, c["name"]), np.zeros((cams["height"], cams["width"], 4), np.uint8))
json.dump(args, open({log!r}, "w"))
"""


@pytest.fixture
def run(tmp_path):
    def _run(**kwargs):
        log = tmp_path / "argv.json"
        binary = tmp_path / "fake-render"
        binary.write_text(FAKE.format(python=sys.executable, log=str(log)))
        binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
        ply = tmp_path / "scene.ply"
        ply.write_bytes(b"")
        renderer = SplatRenderer(None, (8, 8), binary=str(binary), ply_path=str(ply), **kwargs)
        camera = Camera(focal_length=(10.0, 10.0), image_size=(8, 8), principal_point=(4.0, 4.0),
                        position=np.zeros(3, np.float32), rotation=np.eye(3, dtype=np.float32))
        assert len(renderer.render_many([camera])) == 1
        return json.loads(log.read_text())
    return _run


def test_extra_args_are_appended_as_strings(run):
    argv = run(sh_degree=1, extra_args=["--occlude-mesh", "body.ply", "--occlude-margin", 0.015])
    assert argv[-4:] == ["--occlude-mesh", "body.ply", "--occlude-margin", "0.015"]
    assert argv[argv.index("--sh-degree") + 1] == "1"


def test_none_by_default(run):
    assert run()[-2:] == ["--background", "0,0,0"]
