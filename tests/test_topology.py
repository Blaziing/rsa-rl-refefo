"""
Tests para el módulo de topología (Etapa 2 + 3).

Verifica:
- Carga correcta de la topología desde network_mashe.json.
- Número correcto de nodos y enlaces.
- Cálculo de K shortest paths con pesos de longitud.
- Manejo de nodos inexistentes.
"""

from __future__ import annotations

import pytest
from pathlib import Path

from src.topology import TopologyManager
from src.config import NETWORK_JSON, ROUTING


@pytest.fixture(scope="module")
def topology() -> TopologyManager:
    """Fixture: instancia de TopologyManager cargada una sola vez."""
    return TopologyManager(NETWORK_JSON)


class TestTopologyLoad:
    """Etapa 2: Construcción de la topología."""

    def test_nodes_count(self, topology: TopologyManager) -> None:
        """La red REFEFO debe tener 174 nodos (ROADMs)."""
        assert topology.number_of_nodes() == 174

    def test_edges_count(self, topology: TopologyManager) -> None:
        """La red REFEFO debe tener 206 enlaces bidireccionales."""
        assert topology.number_of_edges() == 206

    def test_graph_is_connected(self, topology: TopologyManager) -> None:
        """El grafo debe ser conexo (todos los nodos alcanzables)."""
        import networkx as nx
        G = topology.get_graph()
        assert nx.is_connected(G), "El grafo no es conexo."

    def test_all_edges_have_length(self, topology: TopologyManager) -> None:
        """Todos los enlaces deben tener el atributo length_km."""
        G = topology.get_graph()
        for u, v, data in G.edges(data=True):
            assert ROUTING.weight_attribute in data, (
                f"Enlace {u}-{v} no tiene atributo {ROUTING.weight_attribute}."
            )
            assert data[ROUTING.weight_attribute] > 0, (
                f"Enlace {u}-{v} tiene longitud {data[ROUTING.weight_attribute]} ≤ 0."
            )

    def test_node_index_sequential(self, topology: TopologyManager) -> None:
        """Los índices de nodos deben ser secuenciales desde 0."""
        names = topology.get_node_names()
        assert len(names) == topology.number_of_nodes()
        for i, name in enumerate(names):
            assert topology.get_node_index(name) == i

    def test_known_node_exists(self, topology: TopologyManager) -> None:
        """Nodos conocidos de la red deben existir."""
        known_nodes = ["Mendoza", "Cordoba", "Rosario", "CABA"]
        for node in known_nodes:
            assert node in topology.get_graph(), f"Nodo '{node}' no encontrado."

    def test_known_edge_length(self, topology: TopologyManager) -> None:
        """Verificar longitud de un enlace conocido (Tunuyan-Mendoza = 96 km)."""
        length = topology.get_edge_length("Tunuyan", "Mendoza")
        assert abs(length - 96.0) < 1.0, (
            f"Longitud Tunuyan-Mendoza esperada ~96 km, obtenida {length:.1f} km."
        )


class TestKShortestPaths:
    """Etapa 3: K Shortest Paths."""

    def test_k5_returns_5_paths(self, topology: TopologyManager) -> None:
        """Para pares con muchos caminos, debe retornar exactamente k=5 paths."""
        paths = topology.get_k_shortest_paths("Mendoza", "Cordoba", k=5)
        assert len(paths) == 5, f"Se esperaban 5 paths, se obtuvieron {len(paths)}."

    def test_paths_are_ordered_by_length(self, topology: TopologyManager) -> None:
        """Los paths deben estar ordenados de menor a mayor longitud."""
        paths = topology.get_k_shortest_paths("CABA", "Rosario", k=5)
        lengths = [p[1] for p in paths]
        for i in range(len(lengths) - 1):
            assert lengths[i] <= lengths[i + 1], (
                f"Paths no ordenados: {lengths[i]:.1f} > {lengths[i+1]:.1f} km."
            )

    def test_paths_are_simple(self, topology: TopologyManager) -> None:
        """Todos los paths deben ser simples (sin nodos repetidos).

        NOTA: En la red REFEFO, la capital se llama 'CABA' (no 'Buenos Aires').
        """
        paths = topology.get_k_shortest_paths("Mendoza", "CABA", k=5)
        assert len(paths) > 0, "No se encontraron paths entre Mendoza y CABA."
        for path, length in paths:
            assert len(set(path)) == len(path), f"Path con nodos repetidos: {path}"

    def test_paths_start_and_end_correctly(self, topology: TopologyManager) -> None:
        """Cada path debe comenzar en el origen y terminar en el destino."""
        src, dst = "San Rafael", "Neuquen"
        paths = topology.get_k_shortest_paths(src, dst, k=5)
        assert len(paths) > 0, f"No se encontraron paths entre {src} y {dst}."
        for path, _ in paths:
            assert path[0] == src, f"Path no comienza en {src}: {path}"
            assert path[-1] == dst, f"Path no termina en {dst}: {path}"

    def test_nonexistent_node_raises(self, topology: TopologyManager) -> None:
        """Nodo inexistente debe lanzar KeyError."""
        with pytest.raises(KeyError):
            topology.get_k_shortest_paths("Ciudad Inexistente", "Mendoza", k=5)

    def test_same_node_returns_empty_or_trivial(self, topology: TopologyManager) -> None:
        """Origen == destino no debe causar crash."""
        try:
            paths = topology.get_k_shortest_paths("Mendoza", "Mendoza", k=5)
            # NetworkX puede retornar un path vacío o [nodo] → aceptable
        except Exception as exc:
            pytest.fail(f"Excepción inesperada con origen==destino: {exc}")

    def test_path_length_matches_sum_of_edges(self, topology: TopologyManager) -> None:
        """La longitud del path debe coincidir con la suma de aristas."""
        paths = topology.get_k_shortest_paths("Mendoza", "Rosario", k=1)
        assert paths, "No se encontraron paths entre Mendoza y Rosario."
        path, reported_length = paths[0]
        G = topology.get_graph()
        computed_length = sum(
            G[u][v][ROUTING.weight_attribute]
            for u, v in zip(path[:-1], path[1:])
        )
        assert abs(reported_length - computed_length) < 0.01, (
            f"Longitud reportada {reported_length:.2f} ≠ calculada {computed_length:.2f} km."
        )
