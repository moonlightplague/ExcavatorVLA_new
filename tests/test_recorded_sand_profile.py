"""Regression for Scene 79's float32 footprint/grid discontinuity."""
import ast
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ExcavatorVLA-smolvla"))
from excavator_common.recorded_sand_profile import restore_recorded_sand_polygon

POLYGON = [[-1.8713769912719727, 7.8303751945495605],
           [-1.8713769912719727, 5.430374622344971],
           [.5286229252815247, 5.430374622344971],
           [.5286229252815247, 7.8303751945495605]]
CENTER = [-.6713770031929016, 6.630374908447266]


def runtime():
    polygon = np.asarray(POLYGON, np.float32).copy()
    polygon[2:, 0] += np.float32(2e-7)
    return SimpleNamespace(SAND_SOURCE_POLYGON_XY=polygon,
        SAND_SOURCE_FACE_POLYGONS_XY=None, SAND_CENTER_X=CENTER[0],
        SAND_CENTER_Y=CENTER[1])


class RecordedSandProfileTests(unittest.TestCase):
    def test_archived_polygon_restores_exact_material_count_and_volume(self):
        soil = runtime()
        restore_recorded_sand_polygon(soil, POLYGON, CENTER)
        app = ROOT / "ExcavatorVLA-isaac/scripts/excavator_app"
        source = ast.parse((app / "sand_site_runtime.py").read_text())
        height = next(node for node in source.body
                      if isinstance(node, ast.FunctionDef)
                      and node.name == "initial_sand_height_xy_batch")
        scope = dict(vars(soil), np=np, SAND_FLOOR_Z=0.,
            PILE_HEIGHT=min(6.5, 3 * 9**.35), PILE_CONE_EXPONENT=1.,
            PILE_GAUSSIAN_BLEND=1., PILE_RIM_HEIGHT_FRACTION=.82,
            RIPPLE_AMP=.018, NOISE_SEED=27, NOISE_AMP=.010,
            is_inside_diggable_xy_batch=lambda x, y: np.ones(x.shape, bool))
        exec(compile(ast.Module(body=[height], type_ignores=[]),
                     "<production sand height>", "exec"), scope)
        spec = importlib.util.spec_from_file_location("soil_grid_regression", app / "newton_mpm_soil.py")
        mpm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mpm)
        polygon = soil.SAND_SOURCE_POLYGON_XY
        low, high = polygon.min(0), polygon.max(0)
        scope["current_sand_footprint_bbox_xy"] = lambda: (
            float(low[0]), float(high[0]), float(low[1]), float(high[1]))
        _, layers, dx, dy, _ = mpm.material_layout(scope, .75 * .2)
        self.assertEqual(int(layers.sum()), 10575)
        self.assertAlmostEqual(dx * dy * .15, .003176471235120972, places=16)

    def test_different_geometry_is_rejected_without_mutation(self):
        soil = runtime()
        before = soil.SAND_SOURCE_POLYGON_XY.copy()
        changed = np.asarray(POLYGON) + .001
        with self.assertRaisesRegex(ValueError, "roundoff"):
            restore_recorded_sand_polygon(soil, changed, CENTER)
        np.testing.assert_array_equal(soil.SAND_SOURCE_POLYGON_XY, before)

    def test_center_and_multi_face_source_cannot_be_changed(self):
        with self.assertRaisesRegex(ValueError, "center"):
            restore_recorded_sand_polygon(runtime(), POLYGON, [0., 0.])
        soil = runtime()
        soil.SAND_SOURCE_FACE_POLYGONS_XY = [POLYGON]
        with self.assertRaisesRegex(ValueError, "single footprint"):
            restore_recorded_sand_polygon(soil, POLYGON, CENTER)


if __name__ == "__main__":
    unittest.main()
