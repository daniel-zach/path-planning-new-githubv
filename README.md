# Planejamento de rotas para VANTs com algoritmos evolucionários

Projeto da disciplina de Computação Evolucionária, construído sobre o repositório [gustavo-moura/path-planning](https://github.com/gustavo-moura/path-planning), que reproduz o artigo *Genetic Algorithm Applied in UAV's Path Planning* (IEEE CEC 2020).

O problema: levar um VANT da origem (0, 0) ao destino (0, -10) desviando de 20 áreas proibidas (quadriláteros), em 50 mapas de benchmark. Há também o modo de emergência (EMC), em que algumas áreas viram zonas seguras para pouso.

## O que tem aqui

- **GA híbrido** (algoritmo genético + ray casting para checar colisões), reimplementado no pacote `naboo`, com protocolo experimental fixo (`src/naboo/protocol.py`): mesmos mapas, orçamento de 7.500 avaliações e sementes determinísticas.
- **Melhorias e estudos do GA**: tratamento de restrição por regras (viável sempre vence inviável), diversidade por crowding, ablação de operadores e tamanho de população.
- **NSGA-II** (pymoo) otimizando comprimento × risco de colisão (chance constraint).
- **Baselines**: A\* em grade e RRT\*, avaliados com o mesmo critério de viabilidade.

## Uso

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest

naboo run --out runs/default --workers 4 # GA, modos A, C, F, EMC x 50 mapas
naboo moo --maps 0-49 --out runs/moo # NSGA-II
naboo baselines --maps 0-49 --out runs/baselines # A* e RRT*
naboo compare --baselines runs/baselines --ga runs/default --moo runs/moo --out runs/comparison
```

`naboo <comando> --help` lista as opções. Os números curados ficam em [`results/`](./results).

## Principais resultados

**Reprodução do artigo** (% de mapas com rota viável, 7.500 avaliações):

| Modo | Artigo | Aqui |
|---|---|---|
| A | 74 | 62 |
| C | 92 | 92 |
| F | 64 | 84 |
| EMC | 84 | 100 |

O modo C reproduz; F e EMC saem melhores que no artigo. O orçamento (180 s num Raspberry Pi) foi estimado em avaliações, então os números absolutos dependem dele.

Obs.: sobre o modo A, a queda vem principalmente do orçamento e da variação entre sementes. Com 7.500 avaliações e uma execução por mapa, o A fica em 62%, mas o mesmo orçamento com 3 sementes juntas (n=150) dá 72%, e a variação entre sementes vai de 62% a 84%. Com 20.000 avaliações ele chega a 74%, igual ao artigo.

**Estudos com o GA:**

- Tratar obstáculo como restrição (`rules`) em vez de penalidade sobe o modo A, o mais difícil, de 72% para 93%.
- Trocar o restart por crowding dobra a diversidade, mas não melhora a viabilidade e alonga as rotas.
- Populações grandes prejudicam com 7.500 avaliações (poucas gerações) e deixam de prejudicar com 30.000.
- A mutação `insert` é o operador essencial; o crossover pouco importa.

**Comparação com A\*, RRT\* e NSGA-II** (50 mapas, uma execução por mapa):

| Algoritmo | Viável (%) | Comprimento mediano (m) | Comprimento / A\* |
|---|---|---|---|
| A\* (grade) | 100 | 11,24 | 1,000 |
| RRT\* | 100 | 11,08 | 0,978 |
| GA (A) | 62 | 12,98 | 1,217 |
| GA (C) | 92 | 12,62 | 1,121 |
| GA (F) | 84 | 11,49 | 1,039 |
| NSGA-II (menor comprimento) | 82 | 11,24 | 0,971 |

Os métodos clássicos acham rota viável em todos os mapas e são cerca de 10 vezes mais rápidos (~0,1 s contra ~1,4 s). Quando o GA e o NSGA-II acham rota viável, ela fica no mesmo nível, ou até um pouco mais curta, que a do A\*. Nos 27 mapas em que todos são viáveis, as medianas são 10,40 m (NSGA-II), 10,42 m (RRT\*) e 10,83 m (A\*).

Ressalvas: uma execução por mapa, tempos medidos em processos diferentes e orçamentos de GA e RRT\* que não são equivalentes. O NSGA-II otimiza também o risco; aqui só aparece a ponta de menor comprimento.

## Estrutura

- `src/naboo/`: GA, protocolo, NSGA-II, baselines, análise e CLI
- `tests/`: testes unitários
- `data/maps/`: os 50 mapas (SGL e JSON) e as áreas de emergência
- `results/`: tabelas dos experimentos
- `reports/`: artigo original (PDF e notebook reproduzível) e imagens
- `experiments/`: resultados e notebooks do projeto original
- `design/`: diagramas do fluxo do algoritmo e dos experimentos do projeto original

## Créditos

Algoritmo e artigo originais de G. de Moura Souza e C. F. M. Toledo (doi:10.1109/CEC48606.2020.9185909).
