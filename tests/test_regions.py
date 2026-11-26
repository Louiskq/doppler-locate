import pytest

from doppler_locate.analyze import _heights_spacing
from doppler_locate.regions import COUNTRY_BBOX, country_bbox
from doppler_locate.timeutil import parse_bbox


def test_every_built_in_region_is_a_valid_bbox():
    for code in COUNTRY_BBOX:
        s, w, n, e = parse_bbox(country_bbox(code))
        assert n - s > 0.5 and e - w > 0.5, code


def test_lookup_is_case_insensitive_and_unknown_codes_are_refused():
    assert country_bbox("ie") == country_bbox("IE")
    with pytest.raises(ValueError, match="--bbox"):
        country_bbox("ZZ")


def test_height_grid_is_coarsened_only_for_big_regions():
    assert _heights_spacing((55.85, -3.6, 56.0, -3.2), 100.0) == 100.0
    assert _heights_spacing(parse_bbox(country_bbox("GB")), 100.0) > 200.0
