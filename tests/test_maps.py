import pytest

from naboo.maps import N_MAPS, load_map, map_id_from_path, read_bonus, read_sgl_areas, sgl_path
from naboo.visualization import new_shape


def test_benchmark_data_is_complete():
    assert len(read_bonus()) == N_MAPS
    for i in range(N_MAPS):
        areas = read_sgl_areas(sgl_path(i))
        assert len(areas) == 20
        assert all(len(a) == 4 for a in areas)


def test_scenarios():
    mission = load_map(3, "mission")
    assert len(mission.areas_n) == 20 and mission.areas_b == []
    emerg = load_map(3, "emergency")
    n_bonus = len(read_bonus()[3])
    assert len(emerg.areas_b) == n_bonus and len(emerg.areas_n) == 20 - n_bonus
    with pytest.raises(ValueError):
        load_map(3, "nope")


def test_map_id_from_stem_only(tmp_path):
    # the old helper stripped letters/punctuation from the *whole path* (any digit in a
    # directory name corrupted the id)
    p = tmp_path / "run2024" / "27.sgl"
    assert map_id_from_path(p) == 27


def test_plotting_does_not_mutate_the_map():
    mapa = load_map(0, "mission")
    before = [list(a) for a in mapa.areas_n]
    new_shape(mapa.areas_n[0])
    assert [list(a) for a in mapa.areas_n] == before
