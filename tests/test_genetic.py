import pytest

from naboo.genetic import Genetic, Subject, is_feasible
from naboo.maps import load_map
from naboo.params import get_parameter


def make(mode="C", map_id=5, scenario="mission", **kw):
    mapa = load_map(map_id, scenario)
    return Genetic(Subject, mapa, px0=mapa.origin.x, py0=mapa.origin.y, **get_parameter(mode), **kw)


def signature(ag):
    return (
        ag.evaluations,
        ag.best.fitness,
        [(p["eval"], p["fitness"]) for p in ag.progress],
        ag.best.get_route(),
    )


def test_same_seed_same_run():
    a, b = make(seed=123, max_evaluations=1500), make(seed=123, max_evaluations=1500)
    a.run(), b.run()
    assert signature(a) == signature(b)


def test_different_seed_different_run():
    a, b = make(seed=1, max_evaluations=1500), make(seed=2, max_evaluations=1500)
    a.run(), b.run()
    assert signature(a) != signature(b)


def test_runs_do_not_share_global_random_state():
    import random

    random.seed(0)
    a = make(seed=9, max_evaluations=800)
    a.run()
    random.seed(12345)  # perturbing the global RNG must not change a seeded run
    b = make(seed=9, max_evaluations=800)
    b.run()
    assert signature(a) == signature(b)


@pytest.mark.parametrize("budget", [10, 137, 1000])
def test_evaluation_budget_is_exact(budget):
    ag = make(seed=0, max_evaluations=budget)
    ag.run()
    assert ag.evaluations == budget


def test_fast_and_reference_geometry_follow_the_same_trajectory():
    fast = make(seed=4, max_evaluations=1200, fast_geometry=True)
    ref = make(seed=4, max_evaluations=1200, fast_geometry=False)
    fast.run(), ref.run()
    assert signature(fast) == signature(ref)


def test_progress_is_a_strictly_improving_curve():
    ag = make(seed=3, max_evaluations=2000)
    ag.run()
    fit = [p["fitness"] for p in ag.progress]
    assert fit == sorted(fit, reverse=True) and len(set(fit)) == len(fit)
    assert ag.progress[-1]["fitness"] == ag.best.fitness
    assert all(p["eval"] <= ag.evaluations for p in ag.progress)


def test_route_starts_at_origin_and_respects_horizon():
    ag = make(seed=8, max_evaluations=600)
    best = ag.run()
    assert best.get_route()[0] == [0.0, 0.0]
    assert 1 <= len(best.dna) <= 25


def test_time_limit_still_supported():
    ag = make(seed=1, max_evaluations=None, max_exec_time=0.3)
    ag.run()
    assert ag.evaluations > 0


def test_default_limit_when_nothing_given():
    ag = Genetic(Subject, load_map(0, "mission"), px0=0.0, py0=0.0)
    assert ag.max_exec_time == 1 and ag.max_evaluations is None


def test_invalid_mode_rejected():
    with pytest.raises(ValueError):
        Genetic(Subject, load_map(0, "mission"), planning_mode="plannning")


def test_feasibility_definition():
    # trace = [dist, obstacles, consumption, curvature, dna_len, path_len, (safe_zone)]
    assert is_feasible([0.0, 0, 0, 0, 3, 5.0])
    assert is_feasible([2.0, 0, 0, 0, 3, 5.0])  # exactly 2 m: feasible
    assert not is_feasible([2.01, 0, 0, 0, 3, 5.0])
    assert not is_feasible([0.0, 1, 0, 0, 3, 5.0])  # any obstacle hit
    assert is_feasible([0, 0, 0, 0, 3, 5.0, 1], "emergency")
    assert not is_feasible([0, 0, 0, 0, 3, 5.0, -4.2], "emergency")  # landed outside safe zones


def test_emergency_mode_trace_has_safe_zone_term():
    ag = make("EMC", map_id=3, scenario="emergency", seed=1, max_evaluations=300)
    best = ag.run()
    assert len(best.fitness_trace) == 7 and best.fitness_trace[0] == 0


def test_chance_constraint_mode_runs():
    ag = make("CCC", map_id=3, scenario="mission", seed=1, max_evaluations=100)
    ag.run()
    assert ag.evaluations == 100


# --- operator flags, feasibility rules, diversity ---------------------------------------


def test_default_flags_keep_the_original_algorithm():
    a = make(seed=5, max_evaluations=1500)
    b = make(seed=5, max_evaluations=1500, constraint_handling="penalty", diversity="restart",
             crossover_ops=("OX", "BLX"), mutation_ops=("remove", "insert", "creep", "change"))
    a.run(), b.run()
    assert signature(a) == signature(b)


@pytest.mark.parametrize("kw", [
    {"crossover_ops": ("OX",)}, {"crossover_ops": ()}, {"mutation_ops": ("creep",)},
    {"mutation_ops": ()}, {"constraint_handling": "rules"}, {"diversity": "crowding"},
    {"diversity": "immigrants", "constraint_handling": "rules"},
])
def test_variants_run_and_respect_budget(kw):
    ag = make(seed=2, max_evaluations=700, **kw)
    ag.run()
    assert ag.evaluations == 700


def test_invalid_options_are_rejected():
    with pytest.raises(ValueError):
        make(diversity="nope")
    with pytest.raises(ValueError):
        make(constraint_handling="nope")
    with pytest.raises(ValueError):
        make(crossover_ops=("XX",), max_evaluations=10).run()


def test_no_mutation_ops_keeps_horizon_fixed():
    ag = make(seed=1, max_evaluations=400, mutation_ops=(), crossover_ops=("OX",))
    ag.run()
    assert {len(h["route"]) for h in ag.history if h["parents"]} <= set(range(2, 27))


def test_feasibility_rules_ordering():
    ag = make(seed=0, max_evaluations=5, constraint_handling="rules")
    ag.run()
    a, b = ag.population[0], ag.population[1]
    a.violation, a.fitness, b.violation, b.fitness = 0, 9e9, 3, 1.0
    assert ag._better(a, b) and not ag._better(b, a)
    b.violation = 0
    assert ag._better(b, a)
    a.violation = b.violation = 2
    assert ag._better(b, a)


def test_rules_ignore_obstacle_weight_in_fitness():
    ag = make(seed=0, max_evaluations=50, constraint_handling="rules")
    ag.run()
    for s in ag.population:
        assert s.violation == s.fitness_trace[1]
        assert s.fitness == pytest.approx(
            ag.C_d * s.fitness_trace[0] + ag.C_con * s.fitness_trace[2] + ag.C_cur * s.fitness_trace[3]
            + ag.C_t * s.fitness_trace[4] + ag.C_dist * s.fitness_trace[5])


def test_rules_best_is_never_worse_than_any_seen():
    ag = make(seed=7, max_evaluations=1500, constraint_handling="rules")
    ag.run()
    keys = [(p["violation"], p["fitness"]) for p in ag.progress]
    assert keys == sorted(keys, reverse=True)


@pytest.mark.parametrize("diversity", ["crowding", "immigrants"])
def test_continuous_modes_never_lose_the_best(diversity):
    ag = make(seed=3, max_evaluations=1500, diversity=diversity)
    ag.run()
    assert ag.best in ag.population
    assert ag.best.fitness == min(s.fitness for s in ag.population)


def test_immigrants_are_injected_on_stagnation():
    ag = make(seed=1, max_evaluations=4000, diversity="immigrants")
    ag.run()
    assert ag.immigrants_injected > 0


def test_diversity_trace_recorded():
    ag = make(seed=1, max_evaluations=500)
    ag.run()
    assert ag.diversity_trace and all(v >= 0 for _, v in ag.diversity_trace)
