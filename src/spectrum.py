"""
spectrum.py — Modelo espectral Flex-Grid para la red REFEFO.

Cada enlace de la red tiene un array de 304 slots de 12.5 GHz cada uno.
Este módulo gestiona el estado espectral de todos los enlaces y provee
las operaciones fundamentales de asignación y liberación.

Decisiones de diseño:
- El estado de cada slot se almacena como int (0 = libre, demand_id = ocupado).
  Esto permite rastrear qué demanda ocupa cada slot sin una estructura auxiliar.
- Los slots se numeran de 0 a 303 (frecuencias ascendentes desde 191.3 THz).
- La operación allocate_slots es atómica: o asigna todos los slots del path,
  o no asigna ninguno (para mantener consistencia en caso de fallo parcial).
- La fragmentación se calcula con el índice F = 1 - (mayor_bloque_libre / total_libre),
  que es estándar en la literatura de RSA.
"""

from __future__ import annotations

import logging
import logging.config
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from src.config import FLEX_GRID, LOGGING_CONFIG

logging.config.dictConfig(LOGGING_CONFIG)
logger = logging.getLogger("src.spectrum")

# Alias de tipos
EdgeKey = Tuple[str, str]   # par (nodo_a, nodo_b) ordenado lexicográficamente
DemandId = int


class LinkSpectrum:
    """Estado espectral de un único enlace óptico.

    Cada enlace tiene ``num_slots`` slots, inicialmente todos libres (0).
    Cuando se asigna una demanda, los slots se marcan con su ID de demanda.

    Atributos:
        slots: Array numpy de forma (num_slots,) con dtype int32.
            0 = libre; demand_id > 0 = ocupado por esa demanda.
        num_slots: Número total de slots (304).
    """

    def __init__(self, num_slots: int = FLEX_GRID.num_slots) -> None:
        self.num_slots: int = num_slots
        self.slots: np.ndarray = np.zeros(num_slots, dtype=np.int32)

    def is_available(self, start: int, length: int) -> bool:
        """Verifica si un bloque de slots está disponible.

        Args:
            start: Slot inicial (inclusive).
            length: Número de slots requeridos.

        Returns:
            True si todos los slots en [start, start+length) están libres.
        """
        if start < 0 or start + length > self.num_slots:
            return False
        return bool(np.all(self.slots[start : start + length] == 0))

    def allocate(self, start: int, length: int, demand_id: DemandId) -> bool:
        """Reserva un bloque de slots para una demanda.

        Args:
            start: Slot inicial (inclusive).
            length: Número de slots a reservar.
            demand_id: ID de la demanda que ocupa estos slots.

        Returns:
            True si la asignación tuvo éxito; False si algún slot ya estaba ocupado.
        """
        if not self.is_available(start, length):
            return False
        self.slots[start : start + length] = demand_id
        return True

    def release(self, demand_id: DemandId) -> None:
        """Libera todos los slots ocupados por una demanda.

        Args:
            demand_id: ID de la demanda a liberar.
        """
        self.slots[self.slots == demand_id] = 0

    def find_contiguous_blocks(self, length: int) -> List[Tuple[int, int]]:
        """Encuentra todos los bloques contiguos de slots libres de tamaño ≥ length.

        Args:
            length: Número mínimo de slots contiguos libres requeridos.

        Returns:
            Lista de tuplas ``(start, length)`` con todos los bloques válidos,
            ordenados por posición (índice de inicio).
        """
        blocks: List[Tuple[int, int]] = []
        free_mask = self.slots == 0
        i = 0
        while i < self.num_slots:
            if free_mask[i]:
                # Encontrar el fin del bloque libre
                j = i
                while j < self.num_slots and free_mask[j]:
                    j += 1
                block_len = j - i
                if block_len >= length:
                    blocks.append((i, block_len))
                i = j
            else:
                i += 1
        return blocks

    def occupancy(self) -> float:
        """Fracción de slots ocupados en este enlace.

        Returns:
            Valor en [0.0, 1.0].
        """
        return float(np.sum(self.slots != 0)) / self.num_slots

    def fragmentation_index(self) -> float:
        """Índice de fragmentación espectral de este enlace.

        Usa la fórmula estándar:
            F = 1 - (mayor_bloque_libre / total_slots_libres)

        Un valor de 0 significa que todos los slots libres son contiguos.
        Un valor cercano a 1 significa alta fragmentación.

        Returns:
            Valor en [0.0, 1.0]. Retorna 0.0 si todos los slots están ocupados.
        """
        free_count = int(np.sum(self.slots == 0))
        if free_count == 0:
            return 0.0  # Sin slots libres → sin fragmentación significativa

        # Encontrar el mayor bloque libre
        largest_free = 0
        blocks = self.find_contiguous_blocks(1)
        if blocks:
            largest_free = max(b[1] for b in blocks)

        return 1.0 - (largest_free / free_count)

    def free_slots_count(self) -> int:
        """Número de slots libres en este enlace."""
        return int(np.sum(self.slots == 0))

    def get_snapshot(self) -> np.ndarray:
        """Retorna una copia del estado actual de los slots.

        Returns:
            Array numpy int32 de forma (num_slots,).
        """
        return self.slots.copy()


class SpectrumManager:
    """Gestiona el estado espectral de todos los enlaces de la red.

    Cada enlace se identifica por un par de nodos (A, B) donde A < B
    lexicográficamente (clave canónica para el diccionario).

    Atributos:
        _links: Diccionario EdgeKey → LinkSpectrum.
        _demand_paths: Mapa demand_id → lista de EdgeKeys usadas.
            Necesario para liberar correctamente una demanda en todo su path.
    """

    def __init__(self, edges: List[Tuple[str, str]]) -> None:
        """Inicializa el espectro para todos los enlaces.

        Args:
            edges: Lista de tuplas (nodo_a, nodo_b) representando los enlaces.
                El orden dentro de cada tupla no importa; se canonicalizará.
        """
        self._links: Dict[EdgeKey, LinkSpectrum] = {}
        self._demand_paths: Dict[DemandId, List[EdgeKey]] = {}

        for a, b in edges:
            key = self._make_key(a, b)
            self._links[key] = LinkSpectrum()

        logger.debug("SpectrumManager iniciado con %d enlaces.", len(self._links))

    # ──────────────────────────────────────────────────────────────────────────
    # Métodos privados
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _make_key(a: str, b: str) -> EdgeKey:
        """Crea la clave canónica de un enlace (orden lexicográfico)."""
        return (a, b) if a < b else (b, a)

    def _path_to_edges(self, path: List[str]) -> List[EdgeKey]:
        """Convierte una lista de nodos en lista de EdgeKeys."""
        return [self._make_key(u, v) for u, v in zip(path[:-1], path[1:])]

    # ──────────────────────────────────────────────────────────────────────────
    # API pública
    # ──────────────────────────────────────────────────────────────────────────

    def check_availability(
        self, path: List[str], start_slot: int, num_slots: int
    ) -> bool:
        """Verifica si un bloque espectral está disponible en todos los enlaces del path.

        La asignación en redes ópticas requiere que los slots sean los mismos
        en todos los enlaces del camino (restricción de continuidad espectral).

        Args:
            path: Lista de nodos que forman el camino.
            start_slot: Slot inicial del bloque.
            num_slots: Número de slots requeridos.

        Returns:
            True solo si el bloque está disponible en TODOS los enlaces del path.
        """
        edge_keys = self._path_to_edges(path)
        if getattr(self, "region_links", None) is not None:
            edge_keys = [ek for ek in edge_keys if ek in self.region_links]
            if not edge_keys:
                return True

        for edge_key in edge_keys:
            link = self._links.get(edge_key)
            if link is None:
                logger.debug("Enlace %s no encontrado en el espectro.", edge_key)
                return False
            if not link.is_available(start_slot, num_slots):
                return False
        return True

    def allocate_slots(
        self,
        path: List[str],
        start_slot: int,
        num_slots: int,
        demand_id: DemandId,
    ) -> bool:
        """Asigna un bloque espectral en todos los enlaces de un camino.

        La operación es atómica: si algún enlace no puede asignarse,
        se revierten todas las asignaciones previas.

        Args:
            path: Lista de nodos del camino.
            start_slot: Slot inicial del bloque.
            num_slots: Número de slots requeridos.
            demand_id: ID único de la demanda.

        Returns:
            True si la asignación fue exitosa en todos los enlaces.
        """
        edge_keys = self._path_to_edges(path)

        # Si estamos en modo regional (region_links definido), filtramos edge_keys
        if getattr(self, "region_links", None) is not None:
            edge_keys = [ek for ek in edge_keys if ek in self.region_links]
            if not edge_keys:
                self._demand_paths[demand_id] = []
                return True

        # ── Verificación previa ────────────────────────────────────────────
        for edge_key in edge_keys:
            link = self._links.get(edge_key)
            if link is None or not link.is_available(start_slot, num_slots):
                logger.debug(
                    "Asignación fallida en enlace %s para demanda %d.",
                    edge_key,
                    demand_id,
                )
                return False

        # ── Asignación atómica ─────────────────────────────────────────────
        allocated: List[EdgeKey] = []
        for edge_key in edge_keys:
            if self._links[edge_key].allocate(start_slot, num_slots, demand_id):
                allocated.append(edge_key)
            else:
                # Revertir asignaciones previas (no debería ocurrir tras verificación)
                for prev_key in allocated:
                    self._links[prev_key].release(demand_id)
                logger.error(
                    "Error atómico inesperado al asignar demanda %d.", demand_id
                )
                return False

        # ── Registrar el path de la demanda (para liberación futura) ───────
        self._demand_paths[demand_id] = edge_keys
        logger.debug(
            "Demanda %d asignada: slots [%d, %d) en %d enlaces.",
            demand_id,
            start_slot,
            start_slot + num_slots,
            len(edge_keys),
        )
        return True

    def release_slots(self, demand_id: DemandId) -> None:
        """Libera todos los slots asignados a una demanda en su path.

        Args:
            demand_id: ID de la demanda a liberar.
        """
        edge_keys = self._demand_paths.pop(demand_id, [])
        for edge_key in edge_keys:
            link = self._links.get(edge_key)
            if link is not None:
                link.release(demand_id)
        logger.debug("Demanda %d liberada de %d enlaces.", demand_id, len(edge_keys))

    def find_contiguous_blocks(
        self, path: List[str], num_slots: int
    ) -> List[Tuple[int, int]]:
        """Encuentra bloques espectrales disponibles en todo el camino.

        Intersección de los bloques libres de cada enlace: solo devuelve
        los slots donde todos los enlaces tienen ``num_slots`` slots libres
        contiguos a partir de ese punto.

        Args:
            path: Lista de nodos del camino.
            num_slots: Número de slots contiguos requeridos.

        Returns:
            Lista de tuplas ``(start_slot, bloque_len)`` disponibles
            en todos los enlaces del path, ordenados por posición.
        """
        edge_keys = self._path_to_edges(path)
        if not edge_keys:
            return []

        # Construir máscara binaria de disponibilidad por slot
        # (1 = libre en todos los enlaces, 0 = ocupado en al menos uno)
        combined_free = np.ones(FLEX_GRID.num_slots, dtype=bool)
        for edge_key in edge_keys:
            link = self._links.get(edge_key)
            if link is None:
                return []
            combined_free &= (link.slots == 0)

        # Encontrar bloques contiguos en la máscara combinada
        blocks: List[Tuple[int, int]] = []
        i = 0
        n = FLEX_GRID.num_slots
        while i < n:
            if combined_free[i]:
                j = i
                while j < n and combined_free[j]:
                    j += 1
                block_len = j - i
                if block_len >= num_slots:
                    blocks.append((i, block_len))
                i = j
            else:
                i += 1
        return blocks

    def get_link_occupancy(self, node_a: str, node_b: str) -> float:
        """Fracción de slots ocupados en un enlace.

        Args:
            node_a: Primer nodo del enlace.
            node_b: Segundo nodo del enlace.

        Returns:
            Valor en [0.0, 1.0]. Retorna 0.0 si el enlace no existe.
        """
        key = self._make_key(node_a, node_b)
        link = self._links.get(key)
        return link.occupancy() if link else 0.0

    def get_path_occupancy(self, path: List[str]) -> float:
        """Fracción media de slots ocupados a lo largo de un camino.

        Args:
            path: Lista de nodos del camino.

        Returns:
            Promedio de ocupación de todos los enlaces del path.
        """
        if len(path) < 2:
            return 0.0
        occupancies = [
            self._links[key].occupancy()
            for key in self._path_to_edges(path)
            if key in self._links
        ]
        return float(np.mean(occupancies)) if occupancies else 0.0

    def get_path_fragmentation(self, path: List[str]) -> float:
        """Índice de fragmentación medio a lo largo de un camino.

        Args:
            path: Lista de nodos del camino.

        Returns:
            Promedio del índice de fragmentación de todos los enlaces.
        """
        if len(path) < 2:
            return 0.0
        frags = [
            self._links[key].fragmentation_index()
            for key in self._path_to_edges(path)
            if key in self._links
        ]
        return float(np.mean(frags)) if frags else 0.0

    def get_link_spectrum(self, node_a: str, node_b: str) -> Optional[LinkSpectrum]:
        """Retorna el objeto LinkSpectrum de un enlace (para inspección).

        Args:
            node_a: Primer nodo.
            node_b: Segundo nodo.

        Returns:
            Objeto LinkSpectrum o None si el enlace no existe.
        """
        return self._links.get(self._make_key(node_a, node_b))

    def total_utilization(self) -> float:
        """Fracción global de slots ocupados en toda la red.

        Returns:
            Valor en [0.0, 1.0].
        """
        total_slots = len(self._links) * FLEX_GRID.num_slots
        if total_slots == 0:
            return 0.0
        occupied = sum(
            int(np.sum(link.slots != 0)) for link in self._links.values()
        )
        return occupied / total_slots

    def total_fragmentation(self) -> float:
        """Índice de fragmentación global (media de todos los enlaces).

        Returns:
            Valor en [0.0, 1.0].
        """
        if not self._links:
            return 0.0
        return float(np.mean([link.fragmentation_index() for link in self._links.values()]))

    def reset(self) -> None:
        """Libera todos los slots de todos los enlaces (reset completo)."""
        for link in self._links.values():
            link.slots[:] = 0
        self._demand_paths.clear()
        logger.debug("SpectrumManager reseteado.")
