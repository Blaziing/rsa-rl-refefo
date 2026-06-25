"""
demands.py — Carga y modelado de las demandas de tráfico de la red REFEFO.

Este módulo maneja dos fuentes de demandas:
  1. Demanda_Base.csv: 512 filas con tráfico base (sin k-paths pre-calculados).
  2. Demandas_REFEFO.csv: 4996 filas con k-paths pre-calculados y valores GSNR de GNPy.

Decisiones de diseño:
- La clase Demand es inmutable (dataclass frozen) para garantizar que una vez
  cargada, la demanda no se modifica accidentalmente.
- Los k-paths pre-calculados de REFEFO.csv se almacenan en la demanda para que
  el entorno pueda usarlos directamente si lo desea (sin recalcularlos).
- DemandManager es un iterador que permite recorrer las demandas secuencialmente,
  con soporte para shuffle, reinicio y filtros.
"""

from __future__ import annotations

import csv
import logging
import logging.config
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

from src.config import DEMANDA_BASE_CSV, DEMANDAS_REFEFO_CSV, LOGGING_CONFIG

logging.config.dictConfig(LOGGING_CONFIG)
logger = logging.getLogger("src.demands")


# ──────────────────────────────────────────────────────────────────────────────
# Estructuras de datos
# ──────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PathInfo:
    """Información de un camino pre-calculado por GNPy.

    Atributos:
        k_index: Índice del camino (1 al 5 en el CSV).
        path_direct: Secuencia de nodos del camino directo (más corto).
        path_with_regen: Secuencia completa con puntos de regeneración.
        gsnr_db: GSNR calculado por GNPy para el camino directo (dB).
        is_direct_feasible: True si el camino es viable sin regeneración.
        is_regen_feasible: True si es viable con regeneración.
        regen_count: Número de regeneradores necesarios.
    """

    k_index: int
    path_direct: Tuple[str, ...]           # ciudades del camino directo
    path_with_regen: Tuple[str, ...]       # ciudades incluyendo regeneradores
    gsnr_db: float
    is_direct_feasible: bool
    is_regen_feasible: bool
    regen_count: int


@dataclass(frozen=True)
class Demand:
    """Demanda de tráfico en la red óptica.

    Atributos:
        demand_id: Identificador único (correlativo global).
        source: Ciudad de origen.
        destination: Ciudad de destino.
        bitrate: Tasa de bits requerida en Gbps (100, 200, 300 o 400).
        region: Región geográfica (solo para Demanda_Base).
        precomputed_paths: Lista de PathInfo pre-calculados por GNPy.
            Vacío si proviene de Demanda_Base.csv (sin pre-cálculo).
        iteration: Número de iteración del CSV REFEFO (para trazabilidad).
    """

    demand_id: int
    source: str
    destination: str
    bitrate: float                          # Gbps
    region: str = ""
    precomputed_paths: Tuple[PathInfo, ...] = field(default_factory=tuple)
    iteration: int = -1

    def has_precomputed_paths(self) -> bool:
        """True si la demanda tiene k-paths pre-calculados."""
        return len(self.precomputed_paths) > 0

    def get_path_gsnr(self, k_index: int) -> Optional[float]:
        """Retorna el GSNR pre-calculado del k-ésimo path.

        Args:
            k_index: Índice del path (1-based, igual que en el CSV).

        Returns:
            GSNR en dB, o None si no existe ese path.
        """
        for pi in self.precomputed_paths:
            if pi.k_index == k_index:
                return pi.gsnr_db
        return None


# ──────────────────────────────────────────────────────────────────────────────
# Parsers de CSV
# ──────────────────────────────────────────────────────────────────────────────

def _parse_path_sequence(raw: str) -> Tuple[str, ...]:
    """Parsea una secuencia de nodos separada por ' -> ' o '→'.

    Aplica normalización de nombres para resolver discrepancias entre
    el CSV y el grafo de red (tildes, abreviaciones, etc.).

    Ejemplo: ``"Goya -> San Fabian -> Mar Del Plata"``
    → ``("Goya", "San Fabian", "Mar Del Plata")``
    """
    from src.topology import NODE_NAME_MAP  # import lazy para evitar circular

    if not raw or raw.strip() == "":
        return ()
    # El CSV puede usar ' -> ' (ASCII) o '→' (Unicode)
    if " -> " in raw:
        separator = " -> "
    elif "→" in raw:
        separator = "→"
    elif " - " in raw:
        separator = " - "
    else:
        return (NODE_NAME_MAP.get(raw.strip(), raw.strip()),)
    return tuple(NODE_NAME_MAP.get(node.strip(), node.strip())
                 for node in raw.split(separator))


def _load_demanda_base(csv_path: Path) -> List[Demand]:
    """Carga demandas desde Demanda_Base.csv.

    Formato del CSV:
        Region, Origen, Destino, Cantidad de Enlaces, Velocidad [Gbps], Ruta

    Args:
        csv_path: Ruta al archivo CSV.

    Returns:
        Lista de objetos Demand con demand_id secuencial desde 0.
    """
    demands: List[Demand] = []
    demand_id = 0

    with open(csv_path, encoding="utf-8-sig", newline="") as fh:
        # Usar restkey para manejar posibles columnas extra
        reader = csv.DictReader(fh)
        for row in reader:
            # Limpiar nombres de columna de posibles BOM o espacios
            row = {k.strip(): v.strip() for k, v in row.items() if k}

            try:
                bitrate = float(row.get("Velocidad [Gbps]", 0.0))
                # Agrupar demandas: si Cantidad de Enlaces > 1, crear una sola demanda
                # con el bitrate total (Cantidad × Velocidad)
                qty = int(row.get("Cantidad de Enlaces", 1) or 1)
                total_bitrate = bitrate * qty

                demands.append(
                    Demand(
                        demand_id=demand_id,
                        source=row.get("Origen", "").strip(),
                        destination=row.get("Destino", "").strip(),
                        bitrate=total_bitrate,
                        region=row.get("Region", "").strip(),
                    )
                )
                demand_id += 1
            except (ValueError, KeyError) as exc:
                logger.warning("Fila ignorada en Demanda_Base: %s — %s", row, exc)

    logger.info("Demanda_Base: %d demandas cargadas desde %s", len(demands), csv_path)
    return demands


def _load_demandas_refefo(csv_path: Path, id_offset: int = 0) -> List[Demand]:
    """Carga demandas desde Demandas_REFEFO.csv.

    El CSV tiene múltiples filas por demanda (una por k-path). Se agrupan
    por (Iteración, Source, Destination, Gbps) para construir un Demand
    con todos sus PathInfo asociados.

    Formato del CSV (columnas relevantes):
        Iteración, Source, Destination, Gbps, K_Path,
        GSNR_Direct, Direct_Feasible, Reg_Feasible, Reg_Count,
        Path_Reg, Path_Sequence, Node_*

    Args:
        csv_path: Ruta al archivo CSV.
        id_offset: Desplazamiento para los demand_id (para no colisionar
            con los de Demanda_Base).

    Returns:
        Lista de Demand con PathInfo agrupados.
    """
    from src.topology import TopologyManager
    import networkx as nx

    # Cargar grafo físico para expandir saltos lógicos a físicos continuos
    topo = TopologyManager()
    G = topo.get_graph()

    def remove_loops(path: List[str]) -> List[str]:
        simple_path = []
        node_to_index = {}
        for node in path:
            if node in node_to_index:
                idx = node_to_index[node]
                for cut_node in simple_path[idx + 1:]:
                    if cut_node in node_to_index:
                        del node_to_index[cut_node]
                simple_path = simple_path[:idx + 1]
            else:
                node_to_index[node] = len(simple_path)
                simple_path.append(node)
        return simple_path

    def expand_logical_path(path: Tuple[str, ...]) -> Tuple[str, ...]:
        if len(path) < 2:
            return path
        physical_path = [path[0]]
        for u, v in zip(path[:-1], path[1:]):
            if G.has_edge(u, v):
                physical_path.append(v)
            else:
                if u in G and v in G:
                    try:
                        sp = nx.shortest_path(G, source=u, target=v, weight="length_km")
                        physical_path.extend(sp[1:])
                    except nx.NetworkXNoPath:
                        physical_path.append(v)
                else:
                    physical_path.append(v)
        return tuple(remove_loops(physical_path))

    # Agrupamos filas por (iteracion, source, dest, gbps)
    GroupKey = Tuple[int, str, str, float]
    groups: Dict[GroupKey, List[PathInfo]] = {}
    group_order: List[GroupKey] = []  # para preservar orden de aparición

    with open(csv_path, encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                iter_num = int(row["Iteración"])
                source = row["Source"].strip()
                destination = row["Destination"].strip()
                gbps = float(row["Gbps"])
                k_path = int(row["K_Path"])

                # Parse de la secuencia de nodos del camino directo
                raw_path_seq = row.get("Path_Sequence", "") or ""
                path_direct = expand_logical_path(_parse_path_sequence(raw_path_seq))

                # Parse del camino con regeneración
                raw_path_reg = row.get("Path_Reg", "") or ""
                path_with_regen = expand_logical_path(_parse_path_sequence(raw_path_reg))

                gsnr_db = float(row.get("GSNR_Direct", 0.0) or 0.0)
                direct_feasible = row.get("Direct_Feasible", "False").strip() == "True"
                reg_feasible = row.get("Reg_Feasible", "False").strip() == "True"
                regen_count = int(row.get("Reg_Count", 0) or 0)

                path_info = PathInfo(
                    k_index=k_path,
                    path_direct=path_direct,
                    path_with_regen=path_with_regen,
                    gsnr_db=gsnr_db,
                    is_direct_feasible=direct_feasible,
                    is_regen_feasible=reg_feasible,
                    regen_count=regen_count,
                )

                key: GroupKey = (iter_num, source, destination, gbps)
                if key not in groups:
                    groups[key] = []
                    group_order.append(key)
                groups[key].append(path_info)

            except (ValueError, KeyError) as exc:
                logger.debug("Fila ignorada en Demandas_REFEFO: %s", exc)

    # Construir lista de Demand respetando el orden de aparición
    demands: List[Demand] = []
    for demand_id_local, key in enumerate(group_order):
        iter_num, source, destination, gbps = key
        paths = tuple(
            sorted(groups[key], key=lambda p: p.k_index)
        )
        demands.append(
            Demand(
                demand_id=id_offset + demand_id_local,
                source=source,
                destination=destination,
                bitrate=gbps,
                precomputed_paths=paths,
                iteration=iter_num,
            )
        )

    logger.info(
        "Demandas_REFEFO: %d demandas únicas cargadas desde %s",
        len(demands),
        csv_path,
    )
    return demands


# ──────────────────────────────────────────────────────────────────────────────
# Gestor de demandas
# ──────────────────────────────────────────────────────────────────────────────

class DemandManager:
    """Gestiona y provee acceso iterativo a las demandas de tráfico.

    Combina opcionalmente las dos fuentes de demandas y permite:
    - Iteración secuencial o aleatoria.
    - Reinicio del iterador.
    - Filtros por fuente (base / refefo).
    - Acceso por índice.

    Atributos:
        base_demands: Demandas de Demanda_Base.csv.
        refefo_demands: Demandas de Demandas_REFEFO.csv.
        demands: Lista combinada según la configuración.
    """

    def __init__(
        self,
        base_csv: Path | str = DEMANDA_BASE_CSV,
        refefo_csv: Path | str = DEMANDAS_REFEFO_CSV,
        load_base: bool = True,
        load_refefo: bool = True,
        shuffle: bool = False,
        seed: int = 42,
    ) -> None:
        """Carga las demandas desde los archivos CSV.

        Args:
            base_csv: Ruta a Demanda_Base.csv.
            refefo_csv: Ruta a Demandas_REFEFO.csv.
            load_base: Si True, carga Demanda_Base.csv.
            load_refefo: Si True, carga Demandas_REFEFO.csv.
            shuffle: Si True, mezcla aleatoriamente las demandas.
            seed: Semilla para el shuffle.
        """
        self.base_demands: List[Demand] = []
        self.refefo_demands: List[Demand] = []

        if load_base and Path(base_csv).exists():
            self.base_demands = _load_demanda_base(Path(base_csv))
        elif load_base:
            logger.warning("Demanda_Base.csv no encontrado: %s", base_csv)

        if load_refefo and Path(refefo_csv).exists():
            self.refefo_demands = _load_demandas_refefo(
                Path(refefo_csv), id_offset=len(self.base_demands)
            )
        elif load_refefo:
            logger.warning("Demandas_REFEFO.csv no encontrado: %s", refefo_csv)

        self.demands: List[Demand] = self.base_demands + self.refefo_demands

        if shuffle:
            rng = random.Random(seed)
            rng.shuffle(self.demands)
            logger.info("Demandas mezcladas con semilla %d.", seed)

        self._index: int = 0
        logger.info(
            "DemandManager listo: %d base + %d REFEFO = %d total.",
            len(self.base_demands),
            len(self.refefo_demands),
            len(self.demands),
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Interfaz de iterador
    # ──────────────────────────────────────────────────────────────────────────

    def __iter__(self) -> Iterator[Demand]:
        """Retorna el iterador desde el estado actual."""
        return self

    def __next__(self) -> Demand:
        """Retorna la siguiente demanda.

        Raises:
            StopIteration: Cuando se han procesado todas las demandas.
        """
        if self._index >= len(self.demands):
            raise StopIteration
        demand = self.demands[self._index]
        self._index += 1
        return demand

    def __len__(self) -> int:
        """Número total de demandas."""
        return len(self.demands)

    def __getitem__(self, idx: int) -> Demand:
        """Acceso por índice.

        Args:
            idx: Índice de la demanda.

        Returns:
            Demand en la posición indicada.
        """
        return self.demands[idx]

    def reset(self) -> None:
        """Reinicia el iterador al comienzo de la lista."""
        self._index = 0

    def remaining(self) -> int:
        """Número de demandas que aún no se han procesado."""
        return max(0, len(self.demands) - self._index)

    def current_index(self) -> int:
        """Índice actual del iterador."""
        return self._index

    def get_by_id(self, demand_id: int) -> Optional[Demand]:
        """Busca una demanda por su demand_id.

        Args:
            demand_id: ID único de la demanda.

        Returns:
            Demand encontrada, o None si no existe.
        """
        for d in self.demands:
            if d.demand_id == demand_id:
                return d
        return None

    def get_refefo_only(self) -> "DemandManager":
        """Retorna un DemandManager con solo las demandas REFEFO.

        Útil para aislar el conjunto de entrenamiento RL.
        """
        dm = DemandManager.__new__(DemandManager)
        dm.base_demands = []
        dm.refefo_demands = self.refefo_demands
        dm.demands = list(self.refefo_demands)
        dm._index = 0
        return dm
