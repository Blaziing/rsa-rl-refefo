"""
rsa.py — Operaciones de Routing and Spectrum Assignment (RSA).

Este módulo integra la topología y el espectro para proveer las operaciones
de alto nivel necesarias para asignar demandas en la red REFEFO.

El RSA coordina:
  1. Cálculo de K rutas más cortas (delegado a TopologyManager).
  2. Búsqueda de bloques espectrales disponibles (delegado a SpectrumManager).
  3. Selección de bloques candidatos (N mejores por criterio configurable).
  4. Asignación y liberación de recursos.

Decisiones de diseño:
- El módulo RSA NO implementa la política de selección. La política la decide
  el agente RL (o un algoritmo heurístico para baseline). RSA solo expone
  los candidatos disponibles y ejecuta la acción elegida.
- Los "candidatos" se filtran por disponibilidad espectral pero se ordenan
  de forma neutral (por índice de inicio) para no sesgar al agente.
- La función get_candidates devuelve exactamente lo que el entorno necesita
  para construir su espacio de acción.
"""

from __future__ import annotations

import logging
import logging.config
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from src.config import ENV, FLEX_GRID, LOGGING_CONFIG, ROUTING
from src.demands import Demand
from src.spectrum import SpectrumManager
from src.topology import TopologyManager

logging.config.dictConfig(LOGGING_CONFIG)
logger = logging.getLogger("src.rsa")


# ──────────────────────────────────────────────────────────────────────────────
# Estructuras de datos
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class CandidateBlock:
    """Bloque espectral candidato para una asignación RSA.

    Atributos:
        path_index: Índice del path (0 a K-1).
        path: Lista de nodos del camino.
        start_slot: Slot inicial del bloque candidato.
        num_slots: Número de slots requeridos.
        path_length_km: Longitud física del camino en km.
        occupancy: Ocupación media del path (fracción).
        fragmentation: Fragmentación media del path antes de asignar.
    """

    path_index: int
    path: List[str]
    start_slot: int
    num_slots: int
    path_length_km: float
    occupancy: float
    fragmentation: float


@dataclass
class RSAResult:
    """Resultado de un intento de asignación RSA.

    Atributos:
        success: True si la demanda fue asignada exitosamente.
        demand_id: ID de la demanda procesada.
        path_index: Índice del path utilizado (−1 si bloqueado).
        start_slot: Slot de inicio asignado (−1 si bloqueado).
        num_slots: Número de slots asignados (0 si bloqueado).
        path: Lista de nodos del camino asignado.
        path_length_km: Longitud física del camino asignado.
    """

    success: bool
    demand_id: int
    path_index: int = -1
    start_slot: int = -1
    num_slots: int = 0
    path: List[str] = None  # type: ignore[assignment]
    path_length_km: float = 0.0

    def __post_init__(self) -> None:
        if self.path is None:
            self.path = []


# ──────────────────────────────────────────────────────────────────────────────
# Manager RSA
# ──────────────────────────────────────────────────────────────────────────────

class RSAManager:
    """Coordina las operaciones RSA sobre la red REFEFO.

    Integra TopologyManager y SpectrumManager para:
    - Obtener K-paths candidatos.
    - Generar bloques espectrales disponibles.
    - Ejecutar asignaciones y liberaciones.

    Atributos:
        topology: Referencia al TopologyManager (grafo de la red).
        spectrum: Referencia al SpectrumManager (estado espectral).
        _active_demands: Mapa demand_id → RSAResult de las demandas activas.
    """

    def __init__(
        self,
        topology: TopologyManager,
        spectrum: SpectrumManager,
    ) -> None:
        """Inicializa el RSAManager.

        Args:
            topology: Topología de la red ya construida.
            spectrum: Manager espectral ya inicializado con los enlaces.
        """
        self.topology = topology
        self.spectrum = spectrum
        self._active_demands: Dict[int, RSAResult] = {}
        logger.info("RSAManager inicializado.")

    # ──────────────────────────────────────────────────────────────────────────
    # Utilidades internas
    # ──────────────────────────────────────────────────────────────────────────

    def _slots_for_bitrate(self, bitrate_gbps: float) -> int:
        """Número de slots Flex-Grid necesarios para un bitrate dado.

        Args:
            bitrate_gbps: Tasa de bits en Gbps.

        Returns:
            Número de slots de 12.5 GHz requeridos.

        Raises:
            ValueError: Si el bitrate no está en la tabla de configuración.
        """
        bitrate_int = int(bitrate_gbps)
        slots_map = FLEX_GRID.slots_by_bitrate
        if bitrate_int not in slots_map:
            # Estrategia de fallback: redondear al bitrate más cercano
            closest = min(slots_map.keys(), key=lambda x: abs(x - bitrate_int))
            logger.warning(
                "Bitrate %d Gbps no está en la tabla; usando %d Gbps como proxy.",
                bitrate_int, closest,
            )
            return slots_map[closest]
        return slots_map[bitrate_int]

    # ──────────────────────────────────────────────────────────────────────────
    # API principal: candidatos y asignación
    # ──────────────────────────────────────────────────────────────────────────

    def get_candidates(
        self,
        demand: Demand,
        k: int = ROUTING.k_paths,
        candidates_per_path: int = ENV.candidates_per_path,
        precomputed_paths: Optional[List[List[str]]] = None,
    ) -> Tuple[List[List[str]], List[List[CandidateBlock]]]:
        """Genera los bloques candidatos para una demanda.

        Para cada uno de los K paths, detecta los bloques espectrales
        contiguos disponibles y devuelve los N mejores candidatos.

        Los bloques se ordenan por índice de inicio (posición en el espectro),
        lo que equivale a un ordenamiento neutral que el agente puede aprender
        a explotar o ignorar.

        Args:
            demand: Demanda de tráfico a asignar.
            k: Número máximo de paths a evaluar.
            candidates_per_path: Máximo de bloques candidatos por path.
            precomputed_paths: Opcional. Lista de paths pre-calculados
                (de Demandas_REFEFO.csv). Si se provee, se usan en lugar
                de calcular los K-shortest paths.

        Returns:
            Tupla ``(paths, candidates_per_path_list)`` donde:
            - ``paths``: Lista de paths (listas de nodos), uno por K.
            - ``candidates_per_path_list``: Lista de listas de CandidateBlock.
              Elemento i corresponde a paths[i].
        """
        num_slots = self._slots_for_bitrate(demand.bitrate)

        # ── Obtener paths ─────────────────────────────────────────────────
        if precomputed_paths is not None:
            # Usar paths pre-calculados del CSV REFEFO
            raw_paths = [(p, self._compute_path_length(p)) for p in precomputed_paths]
        else:
            # Calcular K-shortest paths desde la topología
            raw_paths = self.topology.get_k_shortest_paths(
                demand.source, demand.destination, k=k
            )

        paths: List[List[str]] = []
        all_candidates: List[List[CandidateBlock]] = []

        for path_idx, (path, length_km) in enumerate(raw_paths):
            paths.append(path)

            # ── Bloques disponibles en este path ──────────────────────────
            available_blocks = self.spectrum.find_contiguous_blocks(path, num_slots)
            occupancy = self.spectrum.get_path_occupancy(path)
            fragmentation = self.spectrum.get_path_fragmentation(path)

            # ── Seleccionar los N mejores candidatos ──────────────────────
            # Por ahora: los primeros N por índice de inicio (posición)
            # El agente aprenderá a elegir entre ellos.
            selected = available_blocks[:candidates_per_path]

            path_candidates: List[CandidateBlock] = []
            for start_slot, _block_len in selected:
                path_candidates.append(
                    CandidateBlock(
                        path_index=path_idx,
                        path=path,
                        start_slot=start_slot,
                        num_slots=num_slots,
                        path_length_km=length_km,
                        occupancy=occupancy,
                        fragmentation=fragmentation,
                    )
                )
            all_candidates.append(path_candidates)

        return paths, all_candidates

    def _compute_path_length(self, path: List[str]) -> float:
        """Calcula la longitud total de un path en km.

        Args:
            path: Lista de nodos del camino.

        Returns:
            Longitud total en km.
        """
        total = 0.0
        for u, v in zip(path[:-1], path[1:]):
            try:
                total += self.topology.get_edge_length(u, v)
            except KeyError:
                logger.debug("Enlace %s-%s no encontrado; usando longitud 0 de fallback.", u, v)
        return total

    def assign(
        self,
        demand: Demand,
        candidate: CandidateBlock,
    ) -> RSAResult:
        """Ejecuta la asignación de una demanda usando un bloque candidato.

        Args:
            demand: Demanda a asignar.
            candidate: Bloque candidato seleccionado por el agente.

        Returns:
            RSAResult con el resultado de la operación.
        """
        success = self.spectrum.allocate_slots(
            path=candidate.path,
            start_slot=candidate.start_slot,
            num_slots=candidate.num_slots,
            demand_id=demand.demand_id,
        )

        result = RSAResult(
            success=success,
            demand_id=demand.demand_id,
            path_index=candidate.path_index if success else -1,
            start_slot=candidate.start_slot if success else -1,
            num_slots=candidate.num_slots if success else 0,
            path=candidate.path if success else [],
            path_length_km=candidate.path_length_km if success else 0.0,
        )

        if success:
            self._active_demands[demand.demand_id] = result
            logger.debug(
                "Demanda %d asignada: path_idx=%d, slots=[%d, %d), len=%.1f km",
                demand.demand_id,
                candidate.path_index,
                candidate.start_slot,
                candidate.start_slot + candidate.num_slots,
                candidate.path_length_km,
            )
        else:
            logger.debug(
                "Demanda %d bloqueada: no hay slots disponibles.", demand.demand_id
            )

        return result

    def release(self, demand_id: int) -> None:
        """Libera los recursos asignados a una demanda.

        Args:
            demand_id: ID de la demanda a liberar.
        """
        if demand_id in self._active_demands:
            self.spectrum.release_slots(demand_id)
            del self._active_demands[demand_id]
            logger.debug("Demanda %d liberada.", demand_id)
        else:
            logger.warning(
                "Intento de liberar demanda %d que no está activa.", demand_id
            )

    def get_active_demand_count(self) -> int:
        """Número de demandas actualmente asignadas."""
        return len(self._active_demands)

    def is_active(self, demand_id: int) -> bool:
        """True si la demanda está actualmente asignada."""
        return demand_id in self._active_demands

    def reset(self) -> None:
        """Reinicia el estado RSA: libera todas las demandas y resetea el espectro."""
        self._active_demands.clear()
        self.spectrum.reset()
        logger.info("RSAManager reseteado.")
