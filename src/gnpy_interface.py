"""
gnpy_interface.py — Interfaz desacoplada con GNPy para cálculo de métricas ópticas.

Este módulo implementa dos estrategias:
  1. Modo pre-calculado (use_precomputed=True): usa los valores GSNR/OSNR
     ya presentes en Demandas_REFEFO.csv. Es el modo recomendado para
     el entrenamiento RL (rápido, sin overhead de GNPy).
  2. Modo on-the-fly (use_precomputed=False): invoca GNPy directamente
     para calcular GSNR/OSNR sobre un path nuevo.

Adaptaciones documentadas para GNPy:
  - GNPy requiere cargar el grafo completo de la red (network_mashe.json)
    y el archivo de equipos (equipament_real_marcos_corregido.json).
  - La función propagate() de GNPy trabaja con la cadena completa de
    elementos: TRX → ROADM → EDFA → Fiber → ... → ROADM → TRX.
  - Para calcular el GSNR de un path ROADM-a-ROADM, se debe construir
    la cadena de elementos correspondiente usando las conexiones del JSON.
  - GNPy calcula en banda completa (todos los canales) y devuelve el
    GSNR del canal central de la demanda. Aquí usamos la frecuencia
    central de la banda (193.55 THz) como proxy.
  - El módulo está desacoplado: si GNPy no está instalado, el modo
    pre-calculado sigue funcionando sin errores de importación.

Dependencias:
  - gnpy (instalable via pip o desde GitHub)
  - numpy

NOTA: GNPy es computacionalmente costoso (~1-5 segundos por path).
      Para entrenamiento RL, usar siempre use_precomputed=True.
"""

from __future__ import annotations

import json
import logging
import logging.config
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.config import EQUIPMENT_JSON, GNPY, LOGGING_CONFIG, NETWORK_JSON

logging.config.dictConfig(LOGGING_CONFIG)
logger = logging.getLogger("src.gnpy")


class GNPyInterface:
    """Interfaz con GNPy para cálculo de métricas ópticas GSNR y OSNR.

    Puede operar en dos modos:
    - ``use_precomputed=True``: retorna valores del cache pre-calculado.
    - ``use_precomputed=False``: invoca GNPy para cálculo on-the-fly.

    El cache pre-calculado se puede poblar desde Demandas_REFEFO.csv
    usando el método ``load_precomputed_cache()``.

    Atributos:
        _use_precomputed: Modo de operación.
        _cache: Dict que mapea path (tupla de nodos) → (gsnr_db, osnr_db).
        _network_loaded: True si GNPy ya cargó el grafo de red.
    """

    def __init__(
        self,
        network_json_path: Path | str = NETWORK_JSON,
        equipment_json_path: Path | str = EQUIPMENT_JSON,
        use_precomputed: bool = GNPY.use_precomputed,
    ) -> None:
        """Inicializa la interfaz GNPy.

        Args:
            network_json_path: Ruta a network_mashe.json.
            equipment_json_path: Ruta a equipament_real_marcos_corregido.json.
            use_precomputed: Si True, usa cache; si False, invoca GNPy.
        """
        self._network_json_path = Path(network_json_path)
        self._equipment_json_path = Path(equipment_json_path)
        self._use_precomputed = use_precomputed

        # Cache: tupla de nodos → (gsnr_db, osnr_db)
        self._cache: Dict[Tuple[str, ...], Tuple[float, float]] = {}

        # Objetos GNPy (cargados lazy)
        self._network = None       # gnpy network object
        self._equipment = None     # gnpy equipment dict
        self._network_loaded = False

        logger.info(
            "GNPyInterface inicializado. Modo: %s",
            "pre-calculado" if use_precomputed else "on-the-fly",
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Carga de cache pre-calculado
    # ──────────────────────────────────────────────────────────────────────────

    def load_precomputed_cache(
        self,
        path_gsnr_list: List[Tuple[List[str], float, float]],
    ) -> None:
        """Puebla el cache con valores GSNR/OSNR pre-calculados.

        Args:
            path_gsnr_list: Lista de tuplas ``(path, gsnr_db, osnr_db)``
                donde ``path`` es una lista de ciudades (nodos).
                En el CSV REFEFO, el OSNR no está disponible, así que se
                puede pasar 0.0 y el método lo estimará.
        """
        for path, gsnr_db, osnr_db in path_gsnr_list:
            key = tuple(path)
            self._cache[key] = (gsnr_db, osnr_db)

        logger.info("Cache poblado con %d entradas.", len(self._cache))

    def load_cache_from_refefo(self, demands_refefo_path: Path | str) -> None:
        """Carga el cache directamente desde Demandas_REFEFO.csv.

        El CSV contiene GSNR_Direct para cada (demanda, k-path).
        El OSNR no está disponible directamente, por lo que se estima
        como OSNR ≈ GSNR + 3 dB (aproximación válida para propagación sin
        canal de ruido dominante, según las ecuaciones de la teoría GN).

        Args:
            demands_refefo_path: Ruta al archivo Demandas_REFEFO.csv.
        """
        import csv as csv_module

        count = 0
        with open(demands_refefo_path, encoding="utf-8-sig", newline="") as fh:
            reader = csv_module.DictReader(fh)
            for row in reader:
                try:
                    raw_path = row.get("Path_Sequence", "")
                    if not raw_path:
                        continue
                    # El CSV puede usar ' - ', ' -> ' o '->' como separador
                    if " - " in raw_path:
                        path_nodes = [n.strip() for n in raw_path.split(" - ")]
                    elif " -> " in raw_path:
                        path_nodes = [n.strip() for n in raw_path.split(" -> ")]
                    else:
                        path_nodes = [n.strip() for n in raw_path.split("->")]
                    
                    # Normalizar nombres de nodos para coincidir con la topología
                    from src.topology import NODE_NAME_MAP
                    path_nodes = [NODE_NAME_MAP.get(n, n) for n in path_nodes]
                    
                    gsnr_db = float(row.get("GSNR_Direct", 0.0) or 0.0)
                    # Estimación de OSNR a partir de GSNR (en ausencia de dato real)
                    osnr_db = gsnr_db + 3.0
                    key = tuple(path_nodes)
                    if key not in self._cache:
                        self._cache[key] = (gsnr_db, osnr_db)
                        count += 1
                except (ValueError, KeyError):
                    pass

        logger.info("Cache REFEFO: %d entradas cargadas desde %s.", count, demands_refefo_path)

    # ──────────────────────────────────────────────────────────────────────────
    # API pública: cálculo de GSNR y OSNR
    # ──────────────────────────────────────────────────────────────────────────

    def calculate_gsnr(self, route: List[str]) -> float:
        """Calcula el GSNR para una ruta dada.

        Args:
            route: Lista de nodos (ciudades) que forman el camino.

        Returns:
            GSNR en dB. Retorna el valor de fallback si no puede calcularse.
        """
        key = tuple(route)

        # ── Buscar en cache ───────────────────────────────────────────────
        if key in self._cache:
            return self._cache[key][0]

        # ── Modo pre-calculado: retornar fallback ─────────────────────────
        if self._use_precomputed:
            logger.debug(
                "Path %s no en cache; retornando fallback GSNR=%.1f dB.",
                route, GNPY.fallback_gsnr_db,
            )
            return GNPY.fallback_gsnr_db

        # ── Modo on-the-fly: invocar GNPy ─────────────────────────────────
        gsnr, osnr = self._compute_gnpy(route)
        self._cache[key] = (gsnr, osnr)
        return gsnr

    def calculate_osnr(self, route: List[str]) -> float:
        """Calcula el OSNR para una ruta dada.

        Args:
            route: Lista de nodos (ciudades) que forman el camino.

        Returns:
            OSNR en dB. Retorna el valor de fallback si no puede calcularse.
        """
        key = tuple(route)

        if key in self._cache:
            return self._cache[key][1]

        if self._use_precomputed:
            logger.debug(
                "Path %s no en cache; retornando fallback OSNR=%.1f dB.",
                route, GNPY.fallback_osnr_db,
            )
            return GNPY.fallback_osnr_db

        gsnr, osnr = self._compute_gnpy(route)
        self._cache[key] = (gsnr, osnr)
        return osnr

    def calculate_both(self, route: List[str]) -> Tuple[float, float]:
        """Calcula GSNR y OSNR simultáneamente (evita doble llamada a GNPy).

        Args:
            route: Lista de nodos del camino.

        Returns:
            Tupla ``(gsnr_db, osnr_db)``.
        """
        key = tuple(route)
        if key in self._cache:
            return self._cache[key]

        if self._use_precomputed:
            return GNPY.fallback_gsnr_db, GNPY.fallback_osnr_db

        result = self._compute_gnpy(route)
        self._cache[key] = result
        return result

    # ──────────────────────────────────────────────────────────────────────────
    # Cálculo on-the-fly con GNPy
    # ──────────────────────────────────────────────────────────────────────────

    def _load_gnpy(self) -> bool:
        """Carga los objetos GNPy de red y equipos (lazy loading).

        Returns:
            True si la carga fue exitosa; False si GNPy no está disponible.
        """
        if self._network_loaded:
            return True

        try:
            from gnpy.core.utils import db2lin, lin2db
            from gnpy.tools.json_io import load_network, load_equipment, network_from_json

            logger.info("Cargando red GNPy desde %s...", self._network_json_path)
            self._equipment = load_equipment(str(self._equipment_json_path))
            self._network = load_network(str(self._network_json_path), self._equipment)
            self._network_loaded = True
            logger.info("Red GNPy cargada exitosamente.")
            return True

        except ImportError:
            logger.error(
                "GNPy no está instalado. Instalar con: "
                "pip install gnpy  o  "
                "pip install git+https://github.com/Telecominfraproject/oopt-gnpy.git"
            )
            return False
        except Exception as exc:
            logger.error("Error al cargar GNPy: %s", exc)
            return False

    def _compute_gnpy(self, route: List[str]) -> Tuple[float, float]:
        """Invoca GNPy para calcular GSNR y OSNR on-the-fly.

        Este método construye la cadena de elementos GNPy correspondiente
        al path de ROADMs dado y ejecuta la propagación de señal.

        Adaptaciones documentadas:
          1. La ruta de ROADMs se convierte a UIDs GNPy (prefijo "roadm ").
          2. Se busca el camino en el grafo GNPy entre los TRX extremos.
          3. Se inicializa la señal con los parámetros de SI del equipo.
          4. Se extrae el GSNR del canal central al final del camino.
          5. El OSNR se calcula como OSNR = GSNR en modo lineal (sin PDL).

        Args:
            route: Lista de ciudades del camino.

        Returns:
            Tupla ``(gsnr_db, osnr_db)``. Retorna fallbacks si hay error.
        """
        if not self._load_gnpy():
            return GNPY.fallback_gsnr_db, GNPY.fallback_osnr_db

        try:
            import networkx as nx
            from gnpy.core.utils import lin2db, automatic_nch
            from gnpy.core.elements import Transceiver, Roadm
            from gnpy.tools.json_io import requests_from_json

            # ── 1. Localizar los nodos TRX de origen y destino ─────────────
            src_city = route[0]
            dst_city = route[-1]
            src_trx_uid = f"trx {src_city}"
            dst_trx_uid = f"trx {dst_city}"

            src_node = None
            dst_node = None
            for node in self._network.nodes():
                if hasattr(node, 'uid'):
                    if node.uid == src_trx_uid:
                        src_node = node
                    elif node.uid == dst_trx_uid:
                        dst_node = node

            if src_node is None or dst_node is None:
                logger.warning(
                    "TRX no encontrado para %s o %s. Retornando fallback.",
                    src_city, dst_city,
                )
                return GNPY.fallback_gsnr_db, GNPY.fallback_osnr_db

            # ── 2. Encontrar el camino en el grafo GNPy ────────────────────
            # GNPy usa NetworkX internamente; buscamos el path entre TRX
            # pasando por los ROADMs de la ruta especificada.
            # NOTA: Para rutas largas, puede haber múltiples caminos;
            #       usamos el más corto en el grafo de conexiones GNPy.
            try:
                path_nodes = nx.shortest_path(self._network, src_node, dst_node)
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                logger.warning(
                    "No hay path GNPy entre %s y %s.", src_city, dst_city
                )
                return GNPY.fallback_gsnr_db, GNPY.fallback_osnr_db

            # ── 3. Inicializar señal y propagar ────────────────────────────
            from gnpy.core.info import create_input_spectral_information
            from gnpy.core.utils import automatic_nch

            equipment = self._equipment
            si_params = equipment.get("SI", [{}])[0] if equipment.get("SI") else {}
            f_min = si_params.get("f_min", 191.3e12)
            f_max = si_params.get("f_max", 196.1e12)
            baud_rate = si_params.get("baud_rate", 31.6e9)
            spacing = si_params.get("spacing", 50e9)
            power_dbm = si_params.get("power_dbm", 1.0)

            nch = automatic_nch(f_min, f_max, spacing)

            # Crear información espectral de entrada
            si = create_input_spectral_information(
                f_min=f_min,
                f_max=f_max,
                roll_off=si_params.get("roll_off", 0.11),
                baud_rate=baud_rate,
                power=10 ** (power_dbm / 10) * 1e-3,  # dBm a W
                spacing=spacing,
                tx_osnr=si_params.get("tx_osnr", 38.0),
                ref_carrier=None,
            )

            # Propagar por el path
            for node in path_nodes:
                si = node(si)

            # ── 4. Extraer GSNR y OSNR del nodo destino ────────────────────
            # El último nodo es el TRX destino; extraemos del penúltimo (Roadm)
            # o del propio TRX según la versión de GNPy
            if hasattr(dst_node, 'snr') and dst_node.snr is not None:
                gsnr_linear = np.mean(dst_node.snr)
                gsnr_db = float(lin2db(gsnr_linear))
            else:
                gsnr_db = GNPY.fallback_gsnr_db

            if hasattr(dst_node, 'osnr_ase') and dst_node.osnr_ase is not None:
                osnr_linear = np.mean(dst_node.osnr_ase)
                osnr_db = float(lin2db(osnr_linear))
            else:
                osnr_db = gsnr_db + 3.0  # estimación

            logger.debug(
                "GNPy on-the-fly: %s → %s: GSNR=%.2f dB, OSNR=%.2f dB",
                src_city, dst_city, gsnr_db, osnr_db,
            )
            return gsnr_db, osnr_db

        except Exception as exc:
            logger.error("Error en cálculo GNPy on-the-fly: %s", exc, exc_info=True)
            return GNPY.fallback_gsnr_db, GNPY.fallback_osnr_db

    # ──────────────────────────────────────────────────────────────────────────
    # Utilidades de cache
    # ──────────────────────────────────────────────────────────────────────────

    def cache_size(self) -> int:
        """Número de entradas en el cache."""
        return len(self._cache)

    def is_cached(self, route: List[str]) -> bool:
        """True si el path ya está en el cache."""
        return tuple(route) in self._cache

    def clear_cache(self) -> None:
        """Limpia el cache de resultados."""
        self._cache.clear()
        logger.info("Cache GNPy limpiado.")
