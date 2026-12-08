import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")

from usbb.data.tenx import read_rgb

PIXELS = np.random.default_rng(0).integers(0, 256, (6, 8, 3), dtype=np.uint8)


def test_interleaved_rgb_is_read_as_it_is(tmp_path):
    tifffile.imwrite(tmp_path / "image.tif", PIXELS, photometric="rgb")
    np.testing.assert_array_equal(read_rgb(tmp_path / "image.tif")[0], PIXELS)


def test_planar_rgb_is_moved_to_the_last_axis(tmp_path):
    planar = np.moveaxis(PIXELS, -1, 0)
    tifffile.imwrite(tmp_path / "image.tif", planar, photometric="rgb", planarconfig="separate")
    np.testing.assert_array_equal(read_rgb(tmp_path / "image.tif")[0], PIXELS)


def test_alpha_channel_is_dropped(tmp_path):
    rgba = np.concatenate([PIXELS, np.full((6, 8, 1), 255, np.uint8)], axis=-1)
    tifffile.imwrite(tmp_path / "image.tif", rgba, photometric="rgb", extrasamples=["unassalpha"])
    np.testing.assert_array_equal(read_rgb(tmp_path / "image.tif")[0], PIXELS)


@pytest.mark.parametrize("image", [np.zeros((6, 8), np.uint8), PIXELS.astype(np.uint16)])
def test_other_images_are_refused(tmp_path, image):
    tifffile.imwrite(tmp_path / "image.tif", image)
    with pytest.raises(ValueError, match="uint8 RGB or RGBA"):
        read_rgb(tmp_path / "image.tif")
