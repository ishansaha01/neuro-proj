"""viewer.export: array encoding, quantisation, plane outlines, the head check and the page."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

from neurosim.common.grid import Grid2D, Grid3D, PlaneSpec
from neurosim.viewer.export import (
    PAYLOAD_MARKER,
    TEMPLATE_PATH,
    decode_array,
    encode_array,
    plane_outline,
    quantize,
    render_html,
)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint32, np.float32])
def test_encode_round_trips_and_is_byte_identical_for_identical_input(dtype):
    values = (np.arange(60).reshape(3, 4, 5) * 7 % 251).astype(dtype)
    encoded = encode_array(values)
    assert encoded["shape"] == [3, 4, 5] and encoded["dtype"] == np.dtype(dtype).name
    decoded = decode_array(encoded)
    assert decoded.dtype == dtype
    np.testing.assert_array_equal(decoded, values)
    assert encode_array(values.copy())["data"] == encoded["data"]


def test_encode_rejects_other_dtypes():
    with pytest.raises(TypeError, match="uint8, uint32 and float32"):
        encode_array(np.zeros(3, dtype=np.float64))


def test_quantize_error_is_at_most_half_a_step():
    values = np.linspace(1482.0, 3500.0, 1001)
    stored = quantize(values)
    lo, hi = stored["lo"], stored["hi"]
    read_back = lo + decode_array(stored["q"]).astype(np.float64) * (hi - lo) / 255.0
    assert (lo, hi) == (1482.0, 3500.0)
    assert np.max(np.abs(read_back - values)) <= (hi - lo) / 510.0 + 1e-9


def test_quantize_clips_to_a_given_range_and_maps_a_constant_map_to_zero():
    clipped = decode_array(quantize(np.array([-1.0, 0.5, 2.0]), lo=0.0, hi=1.0)["q"])
    np.testing.assert_array_equal(clipped, [0, 128, 255])
    assert not decode_array(quantize(np.full(4, 3.0))["q"]).any()


def test_plane_outline_maps_the_grid_corners_to_voxel_indices():
    head_grid = Grid3D(shape=(20, 20, 20), spacing=1.0e-3, origin=(0.0, 0.0, 0.0))
    # Array centre at (10, 5, 15) mm, lateral along +x, depth along +y.
    plane = PlaneSpec(origin=(0.01, 0.005, 0.015), u_lateral=(1, 0, 0), u_depth=(0, 1, 0))
    # Pixels 2 mm wide; centres at depth 1, 3 mm and lateral -2, 0, 2 mm.
    grid = Grid2D(shape=(2, 3), spacing=2.0e-3, origin=(1.0e-3, -2.0e-3))
    corners = plane_outline(head_grid, plane, grid)
    # Edges: depth 0 to 4 mm, lateral -3 to 3 mm.
    expected = [[7, 5, 15], [13, 5, 15], [13, 9, 15], [7, 9, 15]]
    np.testing.assert_allclose(corners, expected, atol=1e-9)


def test_render_html_embeds_the_payload_so_no_string_can_close_the_script_element():
    payload = {"note": "a </script><script>alert(1)</script> b", "values": [1, 2.5]}
    page = render_html(payload)
    assert PAYLOAD_MARKER not in page
    body = re.search(
        r'<script id="payload" type="application/json">(.*?)</script>', page, flags=re.DOTALL
    ).group(1)
    assert "</" not in body
    assert json.loads(body) == payload


def test_template_holds_the_payload_marker_exactly_once():
    assert TEMPLATE_PATH.read_text(encoding="utf-8").count(PAYLOAD_MARKER) == 1
