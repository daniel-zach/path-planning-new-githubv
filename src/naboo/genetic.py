"""Hybrid Genetic Algorithm (GA + Ray Casting) for UAV path planning.

Algorithm as in Souza & Toledo (IEEE CEC 2020).  Compared with the original module this
version keeps the algorithm unchanged but makes it *reproducible and measurable*:

* every random draw goes through an injectable :class:`random.Random` (``rng`` / ``seed``),
  so a run is a pure function of (map, parameters, seed, budget);
* the stop criterion can be a number of fitness evaluations (``max_evaluations``) -
  deterministic and hardware independent - besides the original wall-clock limit;
* the run records the best-so-far curve and the first feasible solution (both in
  evaluations and in seconds), which is what the experiments need;
* the obstacle penalty can use the vectorised :mod:`naboo.geometry_fast` (default) that
  is verified to be bit-identical to the reference ray-casting loops.
"""

import collections
import random
import time
from math import ceil, cos, sin, sqrt

import numpy as np

from naboo.geometry_fast import ObstacleField
from naboo.model import CartesianPoint
from naboo.utils import (
    euclidean_distance,
    pairwise,
    point_in_polygon,
    segment_in_polygon,
)

Gene = collections.namedtuple("Gene", "a e")
GeneDecoded = collections.namedtuple("GeneDecoded", "x y v al")

# Order of the entries in ``Subject.fitness_trace`` (raw, un-weighted terms).
# In ``emergency`` mode the destination term is fixed to 0 and ``safe_zone`` is appended.
PLANNING_TERMS = (
    "dist_to_goal",
    "obstacles",
    "consumption",
    "curvature",
    "dna_length",
    "path_length",
)
EMERGENCY_TERMS = PLANNING_TERMS + ("safe_zone",)

PLANNING_MODES = ("planning", "emergency", "chance_constraint")
CONSTRAINT_HANDLING = ("penalty", "rules")
DIVERSITY_MODES = ("restart", "crowding", "immigrants")
CROSSOVER_OPS = ("OX", "BLX")
MUTATION_OPS = ("remove", "insert", "creep", "change")
DESCRIPTOR_POINTS = 8


def is_feasible(fitness_trace, planning_mode="planning", goal_radius=2.0):
    """Feasibility label used in the paper, computed from a raw ``fitness_trace``.

    * mission (``planning`` / ``chance_constraint``): no obstacle hit and the last waypoint
      within ``goal_radius`` metres of the destination ("Feasible", Sec. Results);
    * ``emergency``: no obstacle hit and the last waypoint inside a safe (bonus) zone.
    """
    obstacles = fitness_trace[1]
    if planning_mode == "emergency":
        return obstacles == 0 and fitness_trace[6] > 0
    return obstacles == 0 and fitness_trace[0] <= goal_radius


class Subject:
    def __init__(
        self,
        px0=10.0,
        py0=10.0,
        v0=0,
        al0=0,
        v_min=11.1,
        v_max=30.5,
        e_min=-3,
        e_max=3,
        a_min=-2.0,
        a_max=2.0,
        T=10,
        T_min=1,
        T_max=25,
        delta_T=1,
        m=743.0,
        mutation_prob=0.7,
        start_time=None,
        generation=None,
        id=-1,
        rng=None,
        dna=None,
        crossover_ops=CROSSOVER_OPS,
        mutation_ops=MUTATION_OPS,
        **kwargs,
    ):
        # codificação - u:  dna = [Gene, ...],  Gene = (a, e)  (aceleração, variação angular)
        # decodificação - x: dna_decoded = [GeneDecoded, ...], GeneDecoded = (x, y, v, al)
        self.rng = rng if rng is not None else random.Random()

        crossover_ops, mutation_ops = tuple(crossover_ops), tuple(mutation_ops)
        if not set(crossover_ops) <= set(CROSSOVER_OPS):
            raise ValueError(f"crossover_ops must be a subset of {CROSSOVER_OPS}")
        if not set(mutation_ops) <= set(MUTATION_OPS):
            raise ValueError(f"mutation_ops must be a subset of {MUTATION_OPS}")
        self.crossover_ops = crossover_ops
        self.mutation_ops = mutation_ops

        # VANT
        self.gene_decoded_0 = GeneDecoded(px0, py0, v0, al0)
        # NOTE: v_min / v_max are kept for API compatibility but are NOT enforced by the
        # decoding (same as the original code).
        self.v_min = v_min
        self.v_max = v_max
        self.e_min = e_min  # angular-rate bounds (the decoding uses them as radians/step)
        self.e_max = e_max
        self.a_min = a_min  # acceleration bounds (m/s**2)
        self.a_max = a_max

        # Modelo
        self.T_min = T_min  # horizonte de planejamento mínimo
        self.T_max = T_max  # horizonte de planejamento máximo
        self.delta_T = delta_T  # discretização do tempo (s)
        self.m = m

        # Parametros do indivíduo
        self.mutation_prob = mutation_prob
        self.fitness = None
        self.fitness_trace = None
        self.violation = 0.0
        self._descriptor = None
        self.dna = None
        self.dna_decoded = None
        self.start_time = start_time
        self.generation = generation
        self.id = id
        self.parents = []
        self.birth_time = None
        self.eval_idx = None  # index (1-based) of the fitness evaluation that scored it

        if dna is None:
            # horizonte de planejamento (quantidade de waypoints), sorteado em [T_min, T_max]
            self.T = self.rng.randint(T_min, T_max)
            self.spawn()
        else:
            self.T = len(dna)
            self.dna = dna

    def __repr__(self):
        return f"({self.id}, {self.parents})"

    # ---

    def to_dict(self):
        return {
            "id": self.id,
            "generation": self.generation,
            "parents": self.parents,
            "fitness": self.fitness,
            "violation": self.violation,
            "fitness_trace": self.fitness_trace,
            "birth_time": self.birth_time,
            "eval_idx": self.eval_idx,
            "route": self.get_route(),
        }

    # ---

    def set_fitness(self, fitness, fitness_trace, violation=0.0):
        self.fitness = fitness
        self.fitness_trace = fitness_trace
        self.violation = violation

    def set_generation(self, generation):
        self.generation = generation

    def set_id(self, id):
        self.id = id

    def set_parents(self, parent1, parent2):
        self.parents.append(parent1.id)
        self.parents.append(parent2.id)

    # ---

    def spawn(self):
        self.dna = [self._build_gene() for _ in range(self.T)]

    def _build_gene(self):
        # Inicialização aleatória gera valores com distribuição uniforme
        a = self.rng.uniform(self.a_min, self.a_max)
        e = self.rng.uniform(self.e_min, self.e_max)
        return Gene(a, e)

    # ---

    def decode(self):
        self._descriptor = None
        self.dna_decoded = self._decode_gene()
        self.birth_time = (
            time.time() - self.start_time if self.start_time is not None else 0.0
        )

    def _decode_gene(self):
        dna = self.dna
        delta_T = self.delta_T

        dna_decoded = [self.gene_decoded_0]

        for i in range(len(dna)):
            a = dna[i].a
            e = dna[i].e

            px, py, v, al = dna_decoded[i]

            # Equações descritas em (Arantes 2016) - adaptações por Claudio (jan/20)
            _px = px + (v * cos(al) * delta_T) + (a * cos(al) * ((delta_T**2) / 2))
            _py = py + (v * sin(al) * delta_T) + (a * sin(al) * ((delta_T**2) / 2))
            _v = v + (a * delta_T)
            _al = al + (e * delta_T)

            dna_decoded.append(GeneDecoded(_px, _py, _v, _al))

        return dna_decoded

    # ---

    def descriptor(self):
        """Route resampled at ``DESCRIPTOR_POINTS`` equally spaced arc-length positions."""
        if self._descriptor is None:
            xy = np.array([(g.x, g.y) for g in self.dna_decoded])
            seg = np.hypot(*np.diff(xy, axis=0).T)
            arc = np.concatenate(([0.0], np.cumsum(seg)))
            if arc[-1] <= 0:
                self._descriptor = np.repeat(xy[:1], DESCRIPTOR_POINTS, axis=0)
            else:
                t = np.linspace(0.0, arc[-1], DESCRIPTOR_POINTS)
                self._descriptor = np.column_stack(
                    [np.interp(t, arc, xy[:, 0]), np.interp(t, arc, xy[:, 1])]
                )
        return self._descriptor

    def crossover(self, parent2, Specie, **kwargs):
        if self.crossover_ops:
            op = self.rng.choice([self._crossover_ops()[n] for n in self.crossover_ops])
            dna = op(self.dna, parent2.dna)
            dna = self._complete(dna, self.dna, parent2.dna)
        else:
            dna = list(self.dna)
        return self.generate(dna, Specie, **kwargs)

    def _crossover_ops(self):
        return {"OX": self._OX, "BLX": self._BLX_Alpha}

    def _OX(self, dna1, dna2):
        return [self.rng.choice([g1, g2]) for g1, g2 in zip(dna1, dna2)]

    def _BLX_Alpha(self, dna1, dna2):
        dna = []
        for gene1, gene2 in zip(dna1, dna2):
            a = self._blx_alpha_select_gene(gene1.a, gene2.a)
            e = self._blx_alpha_select_gene(gene1.e, gene2.e)
            a = min(max(a, self.a_min), self.a_max)
            e = min(max(e, self.e_min), self.e_max)
            dna.append(Gene(a, e))
        return dna

    def _blx_alpha_select_gene(self, x, y):
        alpha = self.rng.uniform(0, 1)
        d = abs(x - y)
        return self.rng.uniform(min(x, y) - alpha * d, max(x, y) + alpha * d)

    def _complete(self, dna, dna1, dna2):
        # Adiciona os genes restantes da diferença de tamanho entre os dois DNAs
        if len(dna1) > len(dna2):
            bigger, smaller = dna1, dna2
        else:
            bigger, smaller = dna2, dna1

        for i in range(len(smaller) - 1, len(bigger) - 1):
            if self.rng.random() < 0.5:
                dna.append(bigger[i])

        return dna

    def generate(self, dna, Specie, **kwargs):
        # Cria um filho com os mesmos parametros do pai, mas com um dna fornecido
        child = Specie(start_time=self.start_time, rng=self.rng, dna=dna, **kwargs)
        child.decode()
        return child

    # ---

    def mutation(self, mutation_prob=None):
        mutation_prob = self.mutation_prob if not mutation_prob else mutation_prob

        # Tem uma probabilidade mutation_prob de mutar o gene ou não
        if self.rng.random() < mutation_prob:
            # Seleciona aleatoriamente uma das formas de mutação
            if not self.mutation_ops:
                return False
            ops = {
                "remove": self._mutation_remove,
                "insert": self._mutation_insert,
                "creep": self._mutation_creep,
                "change": self._mutation_change,
            }
            new_dna = self.rng.choice([ops[n] for n in self.mutation_ops])(self.dna)

            if new_dna:
                self.dna = new_dna
                self.decode()

            return True
        return False

    def _mutation_change(self, dna):
        # Reinicia genes aleatoriamente (cada gene com 50 % de chance)
        return [
            self._build_gene() if self.rng.random() < 0.5 else gene for gene in dna
        ]

    def _mutation_remove(self, dna):
        # Remove UM gene aleatório do DNA
        if len(dna) > self.T_min:
            i = self.rng.randint(0, len(dna) - 1)
            dna.pop(i)
            return dna
        return None

    def _mutation_insert(self, dna):
        # Insere UM gene aleatório no DNA em uma posição aleatória
        if len(dna) < self.T_max:
            i = self.rng.randint(0, len(dna) - 1)
            dna.insert(i, self._build_gene())
            return dna
        return None

    def _mutation_creep(self, dna):
        # Muta em um pequeno valor aleatorio todos os genes
        return [
            Gene(
                self._mute(gene.a, self.a_min, self.a_max),
                self._mute(gene.e, self.e_min, self.e_max),
            )
            for gene in dna
        ]

    def _mute(self, val, min_val, max_val):
        mutation_rate = self.rng.uniform(0, max_val * 0.5)
        s = self.rng.choice([1, -1])
        val = val * (1 + (mutation_rate * s))
        return min(max(val, min_val), max_val)

    # ---

    def get_route(self):
        return [[gene.x, gene.y] for gene in self.dna_decoded]


class Genetic:
    def __init__(
        self,
        Specie,
        mapa,
        taxa_cross=5,
        population_size=10,
        C_d=1000,
        C_obs=10000,
        C_con=500,
        C_cur=100,
        C_t=10,
        C_dist=1,
        C_z_bonus=-100,
        max_exec_time=None,
        max_evaluations=None,
        min_precision=1.0,
        k_tournament=2,
        gps_imprecision=1,
        big_delta=1,
        planning_mode="planning",
        goal_radius=2.0,
        rng=None,
        seed=None,
        fast_geometry=True,
        constraint_handling="penalty",
        diversity="restart",
        immigrant_frac=0.2,
        **kwargs,
    ):
        if constraint_handling not in CONSTRAINT_HANDLING:
            raise ValueError(f"constraint_handling must be one of {CONSTRAINT_HANDLING}")
        if diversity not in DIVERSITY_MODES:
            raise ValueError(f"diversity must be one of {DIVERSITY_MODES}")
        if planning_mode not in PLANNING_MODES:
            raise ValueError(
                f"planning_mode must be one of {PLANNING_MODES}, got {planning_mode!r}"
            )
        if max_exec_time is None and max_evaluations is None:
            max_exec_time = 1  # original default

        # Modelo
        self.Specie = Specie  # classe (não a instância)
        self.mapa = mapa  # Mapa com as características da missão

        # Parâmetros
        self.taxa_cross = taxa_cross  # crossover: ceil(taxa_cross * population_size) filhos por rodada
        self.population_size = population_size
        self.C_d = C_d  # custo: distância ao destino
        self.C_obs = C_obs  # custo: obstáculos
        self.C_con = C_con  # custo: consumo
        self.C_cur = C_cur  # custo: curvatura
        self.C_t = C_t  # custo: tamanho do DNA (horizonte T)
        self.C_dist = C_dist  # custo: comprimento da rota
        self.C_z_bonus = C_z_bonus  # custo: zonas bonificadoras (< 0 = recompensa)
        self.max_exec_time = max_exec_time  # s (None = sem limite de tempo)
        self.max_evaluations = max_evaluations  # nº de avaliações de fitness (None = sem limite)
        self.min_precision = min_precision  # m: erro de destino abaixo do qual fit_d = 0
        self.k_tournament = k_tournament
        self.gps_imprecision = gps_imprecision
        self.big_delta = big_delta
        self.planning_mode = planning_mode
        self.goal_radius = goal_radius  # m: raio de "viabilidade" usado nas métricas
        # "penalty": obstáculos entram na soma ponderada; "rules": regras de factibilidade
        # (viável > inviável; viáveis por custo; inviáveis por violação, desempate por custo)
        self.constraint_handling = constraint_handling
        # "restart": reinicia a população ao convergir; "crowding": substituição por
        # crowding determinístico, sem reinício; "immigrants": crowding + imigrantes aleatórios
        # no lugar dos piores quando uma rodada não gera nenhum filho aceito
        self.diversity = diversity
        self.immigrant_frac = immigrant_frac

        self.rng = rng if rng is not None else random.Random(seed)
        self.seed = seed

        # Alguns dos valores do kwargs são passados para a instanciação dos indivíduos
        self.kwargs = kwargs

        self.fast_geometry = fast_geometry
        self._field = ObstacleField(mapa.areas_n_inf) if fast_geometry else None

        self._reset_state()

    def _reset_state(self):
        self.population = None
        self.fitnesses = None
        self.best = None
        self.history = []
        self.current_id = 0
        self.generation = 0
        self.start_time = None
        self.evaluations = 0
        self.progress = []  # best-so-far curve: dicts, one per improvement
        self.first_feasible = None  # dict (eval / time / fitness) of the first feasible subject
        self._best_seen = None
        self.diversity_trace = []  # (evaluations, mean pairwise route distance) per round
        self.immigrants_injected = 0

    # ------------------------------------------------------------------
    def run(self, max_exec_time=None, max_evaluations=None, verbose=False, info=False, debug=False):
        if max_exec_time:
            self.max_exec_time = max_exec_time
        if max_evaluations:
            self.max_evaluations = max_evaluations

        self._reset_state()

        # Acompanhamento do tempo (critério de parada)
        self.start_time = time.time()

        # Genesis
        self.population = self._genesis(self.Specie, self.population_size)
        self._decode(self.population)

        # Avaliar
        self.population = self._evaluate_all(self.population)
        self.fitnesses = [s.fitness for s in self.population]

        # Criar História
        self.history = [subject.to_dict() for subject in self.population]

        # Escolher melhor de todos
        self.best = min(self.population, key=self._key)
        self._record_diversity()

        if self.diversity == "restart":
            self._run_restart()
        else:
            self._run_continuous()

        return self.best

    def _breed(self):
        parent1, parent2 = self._tournament(self.population, k=self.k_tournament)
        child = parent1.crossover(parent2, self.Specie, **self.kwargs)
        child.mutation()
        self._evaluate(child)
        self._insert(child, parent1, parent2)

    def _round(self):
        self.flag_newborn = 0
        self.generation += 1
        for _ in range(ceil(self.taxa_cross * self.population_size)):
            if self.stop_criteria():
                break
            self._breed()
        self._record_diversity()

    def _run_restart(self):
        while not self.stop_criteria():
            self.flag_newborn = self.population_size

            while not self.converge() and not self.stop_criteria():
                self._round()

            if self.stop_criteria():
                break

            # Convergiu: reiniciar rotas ("meteoro"), preservando o melhor de todos
            fresh = self._genesis(self.Specie, self.population_size - 1)
            self._decode(fresh)
            fresh = self._evaluate_all(fresh)
            self.population = fresh
            self.fitnesses = [s.fitness for s in fresh]
            self.history.extend([subject.to_dict() for subject in fresh])

            # Nunca matar o melhor de todos
            self.population.append(self.best)
            self.fitnesses.append(self.best.fitness)
            self.best = min(self.population, key=self._key)

    def _run_continuous(self):
        while not self.stop_criteria():
            self._round()
            if self.diversity == "immigrants" and self.flag_newborn == 0:
                self._inject_immigrants()

    def _inject_immigrants(self):
        n = min(ceil(self.immigrant_frac * self.population_size), self.population_size - 1)
        worst = sorted(self.population, key=self._key, reverse=True)
        victims = [s for s in worst if s is not self.best][:n]
        fresh = self._genesis(self.Specie, len(victims))
        self._decode(fresh)
        fresh = self._evaluate_all(fresh)
        for victim, newcomer in zip(victims, fresh):
            self.population[self.population.index(victim)] = newcomer
            newcomer.set_generation(self.generation)
            self.history.append(newcomer.to_dict())
        self.fitnesses = [s.fitness for s in self.population]
        self.immigrants_injected += len(fresh)

    def _evaluate_all(self, subjects):
        """Evaluate while the budget lasts; subjects left unevaluated are dropped."""
        scored = []
        for subject in subjects:
            if self.stop_criteria():
                break
            self._evaluate(subject)
            scored.append(subject)
        return scored

    # ---
    # Ordering: a single key makes every comparison (tournament, replacement, best) consistent.

    def _key(self, subject):
        if self.constraint_handling == "rules":
            return (subject.violation, subject.fitness)
        return (subject.fitness,)

    def _better(self, a, b):
        return self._key(a) < self._key(b)

    def route_distance(self, a, b):
        return float(np.mean(np.linalg.norm(a.descriptor() - b.descriptor(), axis=1)))

    def population_diversity(self):
        d = np.stack([s.descriptor() for s in self.population])
        if len(d) < 2:
            return 0.0
        diff = np.linalg.norm(d[:, None] - d[None, :], axis=3).mean(axis=2)
        n = len(d)
        return float(diff.sum() / (n * (n - 1)))

    def _record_diversity(self):
        self.diversity_trace.append((self.evaluations, self.population_diversity()))

    # ---

    def _evaluate(self, subject):
        """Score ``subject`` (counts against the budget) and update the run bookkeeping."""
        self.evaluations += 1
        subject.eval_idx = self.evaluations
        fitness = self._fitness(subject, self.mapa)

        elapsed = time.time() - self.start_time
        key = self._key(subject)
        if self._best_seen is None or key < self._best_seen:
            self._best_seen = key
            self.progress.append(
                {
                    "eval": self.evaluations,
                    "time": elapsed,
                    "fitness": fitness,
                    "violation": subject.violation,
                    "fitness_trace": list(subject.fitness_trace),
                }
            )
        if self.first_feasible is None and self.is_feasible(subject.fitness_trace):
            self.first_feasible = {
                "eval": self.evaluations,
                "time": elapsed,
                "fitness": fitness,
            }
        return fitness

    def is_feasible(self, fitness_trace):
        return is_feasible(fitness_trace, self.planning_mode, self.goal_radius)

    def _insert(self, child, parent1, parent2):
        # Verifica se um indivíduo é digno de entrar na população e tomar o lugar de um de seus pais
        self.flag_newbest = False

        if self.diversity == "restart":
            if self._better(child, parent1):
                child.set_parents(parent1, parent2)
                self._substitute(child, parent1)
            elif self._better(child, parent2):
                child.set_parents(parent2, parent1)
                self._substitute(child, parent2)
        else:
            # crowding determinístico: o filho só disputa com o pai mais parecido
            near, far = (
                (parent1, parent2)
                if self.route_distance(child, parent1) <= self.route_distance(child, parent2)
                else (parent2, parent1)
            )
            if self._better(child, near):
                child.set_parents(near, far)
                self._substitute(child, near)

        if self._better(child, self.best):
            self.best = child
            self.flag_newbest = True

    def _substitute(self, child, parent):
        i_parent = self.population.index(parent)

        child.set_generation(self.generation)
        child.set_id(self.current_id)
        self.current_id += 1

        self.population.remove(parent)
        self.population.append(child)

        self.fitnesses.pop(i_parent)
        self.fitnesses.append(child.fitness)
        self.flag_newborn += 1

        self.history.append(child.to_dict())

    # ---

    def stop_criteria(self):
        if self.max_evaluations is not None and self.evaluations >= self.max_evaluations:
            return True
        if (
            self.max_exec_time is not None
            and (time.time() - self.start_time) >= self.max_exec_time
        ):
            return True
        return False

    def converge(self):
        # Converge caso nenhum novo indivíduo seja adicinado
        return self.flag_newborn == 0

    # ---

    def _genesis(self, Specie, population_size):
        current_id = self.current_id

        population = [
            Specie(
                start_time=self.start_time,
                generation=self.generation,
                id=current_id + i,
                rng=self.rng,
                **self.kwargs,
            )
            for i in range(population_size)
        ]

        self.current_id = current_id + population_size
        return population

    def _decode(self, population):
        for subject in population:
            subject.decode()
        return True

    # ------------------------------------------------------------------
    # Fitness

    def _fitness(self, subject, mapa):
        if self.planning_mode == "planning":
            return self._fitness_planning(subject, mapa)
        if self.planning_mode == "emergency":
            return self._fitness_emergency(subject, mapa)
        return self._fitness_chance_constraint(subject, mapa)

    def _finish(self, subject, trace, weights):
        violation = 0.0
        if self.constraint_handling == "rules":
            violation = trace[1]
            weights = (w if i != 1 else 0 for i, w in enumerate(weights))
        fitness = sum(w * t for w, t in zip(weights, trace))
        subject.set_fitness(fitness, list(trace), violation)
        return fitness

    def _common_terms(self, subject, mapa):
        return (
            self._f_destination(subject, mapa),
            self._f_obstacles(subject, mapa),
            self._f_consumption(subject),
            self._f_curves(subject),
            self._f_t(subject),
            self._f_distance(subject),
        )

    def _fitness_planning(self, subject, mapa):
        trace = self._common_terms(subject, mapa)
        weights = (self.C_d, self.C_obs, self.C_con, self.C_cur, self.C_t, self.C_dist)
        return self._finish(subject, trace, weights)

    def _fitness_emergency(self, subject, mapa):
        trace = (0,) + self._common_terms(subject, mapa)[1:] + (self._f_z_bonus(subject, mapa),)
        weights = (
            0,
            self.C_obs,
            self.C_con,
            self.C_cur,
            self.C_t,
            self.C_dist,
            self.C_z_bonus,
        )
        return self._finish(subject, trace, weights)

    def _fitness_chance_constraint(self, subject, mapa):
        trace = list(self._common_terms(subject, mapa))
        trace[1] = self._f_obstacles_chance_constraint(subject, mapa)
        weights = (self.C_d, self.C_obs, self.C_con, self.C_cur, self.C_t, self.C_dist)
        return self._finish(subject, trace, weights)

    # --- terms

    def _f_destination(self, subject, mapa):
        # Prioriza rotas que acertem o destino
        A = subject.dna_decoded[-1]  # Último waypoint da rota
        B = mapa.destination
        d = sqrt((B.x - A.x) ** 2 + (B.y - A.y) ** 2)
        # Determina uma precisão mínima aceita
        if d < self.min_precision:
            return 0
        return d

    def _f_distance(self, subject):
        # Prioriza rotas mais curtas
        d = 0
        states = subject.dna_decoded
        for i in range(len(states) - 1):
            A, B = states[i], states[i + 1]
            d += sqrt((B.x - A.x) ** 2 + (B.y - A.y) ** 2)
        return d

    def _f_obstacles(self, subject, mapa):
        # Prioriza rotas que não ultrapassem obstáculos (somente áreas infladas)
        states = subject.dna_decoded
        if self._field is not None:
            return self._field.count([s.x for s in states], [s.y for s in states])
        return self._f_obstacles_reference(subject, mapa)

    def _f_obstacles_reference(self, subject, mapa):
        """Plain-python ray casting, exactly as described in the paper (slow)."""
        count = 0
        for g1, g2 in pairwise(subject.dna_decoded):
            for area_n in mapa.areas_n_inf:
                wp1 = CartesianPoint(g1.x, g1.y)
                wp2 = CartesianPoint(g2.x, g2.y)
                # waypoint dentro de algum obstáculo
                if point_in_polygon(wp1, area_n):
                    count += 1
                # conexão entre waypoints intersecciona algum obstáculo
                if segment_in_polygon(wp1, wp2, area_n):
                    count += 1
        return count

    def _f_obstacles_chance_constraint(self, subject, mapa):
        from naboo.chance_constraint import chance_constraint

        risk = 0
        for gene_decoded in subject.dna_decoded:
            wp = CartesianPoint(gene_decoded.x, gene_decoded.y)
            for area_n in mapa.areas_n_inf:
                risk += chance_constraint(wp, area_n, self.gps_imprecision)
        return risk

    def _f_z_bonus(self, subject, mapa):
        # Ray Casting: o ponto final da rota está em uma região bonificadora?
        count = 0
        distances = []

        last = subject.dna_decoded[-1]
        wp1 = CartesianPoint(last.x, last.y)

        for area in mapa.areas_b:
            if point_in_polygon(wp1, area):
                count += 1
            # distância do último ponto da rota até a zona bonificadora
            distances.append(euclidean_distance(wp1, area[0]))

        if count == 0:
            # quanto mais longe de uma zona bonificadora, pior
            count = -sum(distances)

        return count

    def _f_consumption(self, subject):
        # Prioriza rotas com menor consumo de combustível (bateria)
        return sum(gene.a**2 for gene in subject.dna)

    def _f_curves(self, subject):
        # Prioriza rotas que evitem fazer curvas desnecessárias
        return (1 / subject.e_max) * sum(abs(gene.e) for gene in subject.dna)

    def _f_t(self, subject):
        # Prioriza rotas com menor quantidade de waypoints
        return len(subject.dna)

    # ---

    def _tournament(self, population, k=2):
        parents = []
        for _ in range(2):
            local_best = self.rng.choice(population)
            for _ in range(k - 1):
                a = self.rng.choice(population)
                if self._better(a, local_best):
                    local_best = a
            parents.append(local_best)

        # Retorna o resultado de duas batalhas
        return parents[0], parents[1]
