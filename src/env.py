"""
env.py — Entorno Gymnasium REFEFOEnv para el problema RSA con RL.

Este módulo implementa el entorno de Reinforcement Learning compatible
con la interfaz Gymnasium (gym.Env), listo para ser usado con PPO de
Stable-Baselines3.

Diseño del entorno:
  - Cada episodio procesa una secuencia de demandas de tráfico.
  - En cada step, el agente elige (ruta, bloque_espectral).
  - La observación incluye información de la demanda actual y de los 5 paths.
  - La acción es discreta: índice en [0, 14] → (path_idx, block_idx).
  - La recompensa es multiobjetivo con pesos configurables.

Espacio de observación (28 dimensiones):
  [0]   source_id / num_nodes
  [1]   destination_id / num_nodes
  [2]   bitrate / 400.0
  [3..7]  path_0: [length/max_len, occupancy, frag, gsnr/30, osnr/40]
  [8..12] path_1: ...
  [13..17] path_2: ...
  [18..22] path_3: ...
  [23..27] path_4: ...

Espacio de acción (15 acciones discretas):
  acción i → path_idx = i // 3, block_idx = i % 3
  Si el bloque no existe (path/bloque inválido), la acción se considera
  inválida y se asigna recompensa de bloqueo.
"""

from __future__ import annotations

import logging
import logging.config
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from src.config import ENV, FLEX_GRID, LOGGING_CONFIG, REWARD, ROUTING
from src.demands import Demand, DemandManager
from src.gnpy_interface import GNPyInterface
from src.metrics import AssignmentEvent, MetricsCollector
from src.rsa import CandidateBlock, RSAManager
from src.spectrum import SpectrumManager
from src.topology import TopologyManager

logging.config.dictConfig(LOGGING_CONFIG)
logger = logging.getLogger("src.env")


class REFEFOEnv(gym.Env):
    """Entorno Gymnasium para RSA sobre la red óptica REFEFO.

    El entorno modela la llegada secuencial de demandas y el agente
    debe asignar simultáneamente ruta y bloque espectral.

    Atributos:
        topology: Topología de la red (grafo NetworkX).
        spectrum: Estado espectral de todos los enlaces.
        rsa: Manager de operaciones RSA.
        gnpy: Interfaz con GNPy para métricas ópticas.
        demand_manager: Gestor de demandas de tráfico.
        metrics: Colector de métricas de evaluación.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        demand_manager: Optional[DemandManager] = None,
        use_refefo_only: bool = True,
        shuffle_demands: bool = True,
        render_mode: Optional[str] = None,
        seed: Optional[int] = None,
        region_name: Optional[str] = None,
        congest_with_base: bool = True,
    ) -> None:
        """Inicializa el entorno REFEFOEnv.

        Args:
            demand_manager: Manager de demandas. Si es None, se crea uno
                por defecto con los archivos del proyecto.
            use_refefo_only: Si True, solo usa demandas de Demandas_REFEFO.csv
                (que tienen k-paths y GSNR pre-calculados).
            shuffle_demands: Si True, mezcla las demandas en cada episodio.
            render_mode: Modo de renderizado ('human' o None).
            seed: Semilla para reproducibilidad.
            region_name: Opcional, nombre de la región a restringir en asignación.
            congest_with_base: Si True, pre-asigna las demandas de Demanda_Base.csv como tráfico de fondo fijo.
        """
        super().__init__()

        self.render_mode = render_mode
        self._seed = seed or ENV.seed
        self._shuffle_demands = shuffle_demands
        self.congest_with_base = congest_with_base

        # ── Inicializar topología ──────────────────────────────────────────
        logger.info("Inicializando entorno REFEFOEnv...")
        self.topology = TopologyManager()
        self._num_nodes = self.topology.number_of_nodes()
        logger.info("Topología: %d nodos, %d enlaces.", 
                    self._num_nodes, self.topology.number_of_edges())

        # ── Inicializar espectro ───────────────────────────────────────────
        graph = self.topology.get_graph()
        edges = list(graph.edges())
        self.spectrum = SpectrumManager(edges)

        # ── Inicializar modo regional si corresponde ────────────────────────
        self.region_name = region_name
        if region_name:
            # Obtener mapeos y nodos de la región
            from src.config import NETWORK_JSON
            node_to_region, region_to_nodes = TopologyManager.get_region_mappings(NETWORK_JSON)
            if region_name in region_to_nodes:
                r_nodes = set(region_to_nodes[region_name])
                # Obtener vecinos físicos de los nodos de la región
                neighbor_nodes = set()
                for node in r_nodes:
                    if node in graph:
                        for neighbor in graph.neighbors(node):
                            if neighbor not in r_nodes:
                                neighbor_nodes.add(neighbor)
                
                # Consolidar enlaces regionales y de frontera
                region_links = set()
                for u, v in graph.edges():
                    u_norm = TopologyManager.normalize_node_name(u)
                    v_norm = TopologyManager.normalize_node_name(v)
                    if u_norm in r_nodes or v_norm in r_nodes:
                        # Crear clave canónica
                        key = (u_norm, v_norm) if u_norm < v_norm else (v_norm, u_norm)
                        region_links.add(key)
                
                # Guardar enlaces en spectrum para filtrar asignaciones
                self.spectrum.region_links = region_links
                logger.info("Modo regional activo para '%s': %d nodos locales, %d vecinos, %d enlaces monitoreados",
                            region_name, len(r_nodes), len(neighbor_nodes), len(region_links))

        # ── Inicializar RSA ────────────────────────────────────────────────
        self.rsa = RSAManager(self.topology, self.spectrum)

        # ── Inicializar GNPy ──────────────────────────────────────────────
        self.gnpy = GNPyInterface(use_precomputed=True)
        self.gnpy.load_cache_from_refefo(
            demands_refefo_path=__import__("src.config", fromlist=["DEMANDAS_REFEFO_CSV"]).DEMANDAS_REFEFO_CSV
        )

        # ── Cargar demandas ────────────────────────────────────────────────
        if demand_manager is None:
            dm = DemandManager(
                load_base=not use_refefo_only,
                load_refefo=True,
                shuffle=shuffle_demands,
                seed=self._seed
            )
            if use_refefo_only:
                self.demand_manager = dm.get_refefo_only()
            else:
                self.demand_manager = dm
        else:
            self.demand_manager = demand_manager

        # ── Métricas ───────────────────────────────────────────────────────
        self.metrics = MetricsCollector(spectrum=self.spectrum)

        # ── Espacios de observación y acción ──────────────────────────────
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(ENV.obs_dim,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(ENV.action_dim)

        # ── Estado interno del episodio ────────────────────────────────────
        self._current_demand: Optional[Demand] = None
        self._current_paths: List[List[str]] = []
        self._current_candidates: List[List[CandidateBlock]] = []
        self._episode_demands_processed: int = 0
        self._demand_iterator = iter(self.demand_manager)
        self.base_events: List[AssignmentEvent] = []

        logger.info(
            "REFEFOEnv listo. Demandas: %d, obs_dim=%d, action_dim=%d.",
            len(self.demand_manager),
            ENV.obs_dim,
            ENV.action_dim,
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Gymnasium API: reset
    # ──────────────────────────────────────────────────────────────────────────

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reinicia el entorno al comienzo de un nuevo episodio.

        Libera todos los recursos espectrales y carga la primera demanda.

        Args:
            seed: Semilla aleatoria (para compatibilidad con Gymnasium API).
            options: Opciones adicionales (no usadas actualmente).

        Returns:
            Tupla ``(observation, info)`` con la observación inicial y
            metadatos del estado.
        """
        super().reset(seed=seed)

        # Resetear estado de la red
        self.rsa.reset()
        self.base_events = []
        if self.congest_with_base:
            self._preallocate_base_demands()
        self.metrics.reset()

        # Resetear iterador de demandas
        if self._shuffle_demands:
            rng = random.Random(seed or self._seed)
            rng.shuffle(self.demand_manager.demands)
        self.demand_manager.reset()
        self._demand_iterator = iter(self.demand_manager)
        self._episode_demands_processed = 0

        # Cargar la primera demanda
        obs, info = self._load_next_demand()
        return obs, info

    # ──────────────────────────────────────────────────────────────────────────
    # Gymnasium API: step
    # ──────────────────────────────────────────────────────────────────────────

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Ejecuta una acción en el entorno.

        Args:
            action: Índice de acción en [0, action_dim).
                path_idx = action // candidates_per_path
                block_idx = action % candidates_per_path

        Returns:
            Tupla ``(obs, reward, terminated, truncated, info)``.
        """
        assert self._current_demand is not None, "Llamar reset() antes de step()."

        # ── Decodificar acción ─────────────────────────────────────────────
        path_idx = action // ENV.candidates_per_path
        block_idx = action % ENV.candidates_per_path

        # ── Ejecutar asignación ───────────────────────────────────────────
        reward, success, gsnr_db, osnr_db, path_length_km, num_hops, start_slot, num_slots, assigned_path = self._try_assign(
            path_idx, block_idx
        )

        # ── Registrar métrica ──────────────────────────────────────────────
        self.metrics.record_assignment(
            demand_id=self._current_demand.demand_id,
            accepted=success,
            path_length_km=path_length_km,
            gsnr_db=gsnr_db,
            osnr_db=osnr_db,
            num_hops=num_hops,
            bitrate_gbps=self._current_demand.bitrate,
            start_slot=start_slot,
            num_slots=num_slots,
            path=assigned_path,
        )
        self._episode_demands_processed += 1

        # ── Cargar siguiente demanda ───────────────────────────────────────
        try:
            obs, info = self._load_next_demand()
            terminated = False
        except StopIteration:
            # Episodio terminado: no quedan demandas
            obs = np.zeros(ENV.obs_dim, dtype=np.float32)
            terminated = True
            info = {
                "episode_demands": self._episode_demands_processed,
                **self.metrics.get_summary(),
            }
            logger.info(
                "Episodio finalizado. Demandas: %d, BP: %.4f",
                self._episode_demands_processed,
                self.metrics.blocking_probability(),
            )

        # ── Info adicional ─────────────────────────────────────────────────
        if not terminated:
            info["demand_id"] = self._current_demand.demand_id if self._current_demand else -1
            info["accepted"] = success
            info["reward"] = reward

        return obs, float(reward), terminated, False, info

    # ──────────────────────────────────────────────────────────────────────────
    # Lógica interna
    # ──────────────────────────────────────────────────────────────────────────

    def _load_next_demand(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Carga la siguiente demanda y computa los candidatos.

        Returns:
            Tupla ``(observation, info)``.

        Raises:
            StopIteration: Si no hay más demandas en el episodio.
        """
        demand = next(self._demand_iterator)
        self._current_demand = demand

        # ── Obtener paths ─────────────────────────────────────────────────
        # Si la demanda tiene paths pre-calculados (REFEFO), usarlos
        if demand.has_precomputed_paths():
            precomputed = [
                list(pi.path_direct)
                for pi in demand.precomputed_paths
                if pi.path_direct
            ]
        else:
            precomputed = None

        paths, candidates = self.rsa.get_candidates(
            demand=demand,
            k=ROUTING.k_paths,
            candidates_per_path=ENV.candidates_per_path,
            precomputed_paths=precomputed,
        )
        self._current_paths = paths
        self._current_candidates = candidates

        obs = self._build_observation(demand, paths, candidates)
        info = {
            "demand_id": demand.demand_id,
            "source": demand.source,
            "destination": demand.destination,
            "bitrate": demand.bitrate,
            "num_paths": len(paths),
        }
        return obs, info

    def _build_observation(
        self,
        demand: Demand,
        paths: List[List[str]],
        candidates: List[List[CandidateBlock]],
    ) -> np.ndarray:
        """Construye el vector de observación normalizado.

        Estructura:
          [0] src_id / num_nodes
          [1] dst_id / num_nodes
          [2] bitrate / 400.0
          [3..27] 5 × (length/max, occupancy, fragmentation, gsnr/30, osnr/40)

        Args:
            demand: Demanda actual.
            paths: Lista de paths (listas de nodos).
            candidates: Lista de listas de CandidateBlock.

        Returns:
            Array numpy float32 de forma (28,).
        """
        obs = np.zeros(ENV.obs_dim, dtype=np.float32)

        # ── Demanda ────────────────────────────────────────────────────────
        try:
            src_id = self.topology.get_node_index(demand.source)
        except KeyError:
            src_id = 0
        try:
            dst_id = self.topology.get_node_index(demand.destination)
        except KeyError:
            dst_id = 0

        obs[0] = src_id / max(self._num_nodes - 1, 1)
        obs[1] = dst_id / max(self._num_nodes - 1, 1)
        obs[2] = demand.bitrate / 400.0

        # ── Paths ──────────────────────────────────────────────────────────
        offset = 3  # los primeros 3 slots son de la demanda
        num_features = ENV.path_features  # 5 features por path

        for pi in range(ENV.num_candidate_paths):
            base = offset + pi * num_features

            if pi < len(paths):
                path = paths[pi]
                length_km = sum(
                    self.topology.get_graph()[u][v][ROUTING.weight_attribute]
                    for u, v in zip(path[:-1], path[1:])
                    if self.topology.get_graph().has_edge(u, v)
                )
                occupancy = self.spectrum.get_path_occupancy(path)
                fragmentation = self.spectrum.get_path_fragmentation(path)

                # GSNR/OSNR: buscar en pre-calculados o en cache GNPy
                gsnr_db, osnr_db = self._get_path_quality(demand, pi, path)
                is_available = 1.0 if (pi < len(candidates) and len(candidates[pi]) > 0) else 0.0

                obs[base + 0] = min(length_km / ROUTING.max_path_length_km, 1.0)
                obs[base + 1] = occupancy
                obs[base + 2] = fragmentation
                obs[base + 3] = np.clip(gsnr_db / ENV.gsnr_max_db, 0.0, 1.0)
                obs[base + 4] = np.clip(osnr_db / ENV.osnr_max_db, 0.0, 1.0)
                obs[base + 5] = is_available
            else:
                # Padding: path no existe → ceros (ya inicializado)
                pass

        return obs

    def _get_path_quality(
        self,
        demand: Demand,
        path_idx: int,
        path: List[str],
    ) -> Tuple[float, float]:
        """Obtiene GSNR y OSNR para un path dado.

        Prioridad:
        1. Valor pre-calculado en el PathInfo de la demanda.
        2. Cache de GNPy (de load_cache_from_refefo).
        3. Fallback (0.0).

        Args:
            demand: Demanda actual.
            path_idx: Índice del path (0-based).
            path: Lista de nodos del path.

        Returns:
            Tupla ``(gsnr_db, osnr_db)``.
        """
        # ── 1. PathInfo pre-calculado (REFEFO CSV) ────────────────────────
        if demand.has_precomputed_paths() and path_idx < len(demand.precomputed_paths):
            pi = demand.precomputed_paths[path_idx]
            gsnr_db = pi.gsnr_db
            osnr_db = gsnr_db + 3.0  # estimación si OSNR no disponible
            if gsnr_db > 0:
                return gsnr_db, osnr_db

        # ── 2. Cache GNPy ─────────────────────────────────────────────────
        gsnr_db, osnr_db = self.gnpy.calculate_both(path)
        if gsnr_db > 0:
            return gsnr_db, osnr_db

        # ── 3. Fallback ───────────────────────────────────────────────────
        return 0.0, 0.0

    def _try_assign(
        self, path_idx: int, block_idx: int
    ) -> Tuple[float, bool, float, float, float, int, int, int, List[str]]:
        """Intenta asignar la demanda actual con el path y bloque dado.

        Args:
            path_idx: Índice del path elegido (0-based).
            block_idx: Índice del bloque candidato elegido (0-based).

        Returns:
            Tupla ``(reward, success, gsnr_db, osnr_db, path_length_km, num_hops, start_slot, num_slots, path)``.
        """
        demand = self._current_demand
        assert demand is not None

        # ── Verificar que path_idx y block_idx son válidos ─────────────────
        if (
            path_idx >= len(self._current_candidates)
            or block_idx >= len(self._current_candidates[path_idx])
        ):
            # Acción inválida → bloqueo
            reward = self._compute_reward(
                accepted=False,
                path_length_km=0.0,
                gsnr_db=0.0,
                osnr_db=0.0,
                occupancy=1.0,
                fragmentation_delta=0.0,
            )
            return reward, False, 0.0, 0.0, 0.0, 0, -1, 0, []

        candidate = self._current_candidates[path_idx][block_idx]
        path = candidate.path

        # ── GSNR/OSNR ──────────────────────────────────────────────────────
        gsnr_db, osnr_db = self._get_path_quality(demand, path_idx, path)

        # ── Fragmentación antes de asignar ────────────────────────────────
        frag_before = self.spectrum.get_path_fragmentation(path)

        # ── Intentar asignación ───────────────────────────────────────────
        result = self.rsa.assign(demand, candidate)

        if result.success:
            frag_after = self.spectrum.get_path_fragmentation(path)
            frag_delta = max(0.0, frag_after - frag_before)
            reward = self._compute_reward(
                accepted=True,
                path_length_km=candidate.path_length_km,
                gsnr_db=gsnr_db,
                osnr_db=osnr_db,
                occupancy=candidate.occupancy,
                fragmentation_delta=frag_delta,
            )
            num_hops = len(path) - 1
            return reward, True, gsnr_db, osnr_db, candidate.path_length_km, num_hops, result.start_slot, result.num_slots, result.path
        else:
            reward = self._compute_reward(
                accepted=False,
                path_length_km=0.0,
                gsnr_db=0.0,
                osnr_db=0.0,
                occupancy=1.0,
                fragmentation_delta=0.0,
            )
            return reward, False, 0.0, 0.0, 0.0, 0, -1, 0, []

    def _compute_reward(
        self,
        accepted: bool,
        path_length_km: float,
        gsnr_db: float,
        osnr_db: float,
        occupancy: float,
        fragmentation_delta: float,
    ) -> float:
        """Calcula la recompensa multiobjetivo.

        La recompensa combina:
        - Componente de aceptación (dominante: ±100)
        - Componente de calidad óptica (GSNR, OSNR)
        - Componente de eficiencia de ruta (distancia)
        - Componente de ocupación espectral
        - Penalización por fragmentación

        Todos los componentes secundarios están normalizados en [0, 1]
        para que la escala sea comparable.

        Args:
            accepted: Si la demanda fue aceptada.
            path_length_km: Longitud del path asignado.
            gsnr_db: GSNR del path en dB.
            osnr_db: OSNR del path en dB.
            occupancy: Ocupación media del path antes de asignar.
            fragmentation_delta: Aumento en el índice de fragmentación.

        Returns:
            Recompensa escalar.
        """
        w = REWARD

        if not accepted:
            return -w.w_acceptance

        # ── Componente de aceptación ───────────────────────────────────────
        r_acceptance = w.w_acceptance  # +100

        # ── Componente de distancia ────────────────────────────────────────
        # Premiar rutas más cortas: r_dist ∈ [0, 1] → 1 para rutas cortas
        max_len = ROUTING.max_path_length_km
        r_distance = 1.0 - min(path_length_km / max_len, 1.0)

        # ── Componente GSNR ────────────────────────────────────────────────
        # Premiar GSNR alto: normalizado en [0, 1]
        gsnr_norm = np.clip(gsnr_db / ENV.gsnr_max_db, 0.0, 1.0)
        r_gsnr = float(gsnr_norm)

        # ── Componente OSNR ────────────────────────────────────────────────
        osnr_norm = np.clip(osnr_db / ENV.osnr_max_db, 0.0, 1.0)
        r_osnr = float(osnr_norm)

        # ── Componente de ocupación ────────────────────────────────────────
        # Premiar caminos menos congestionados: r_occ ∈ [0, 1]
        r_occupancy = 1.0 - occupancy

        # ── Componente de fragmentación ────────────────────────────────────
        # Penalizar aumento de fragmentación: r_frag ∈ [0, 1]
        r_fragment = np.clip(fragmentation_delta, 0.0, 1.0)

        # ── Suma ponderada ─────────────────────────────────────────────────
        reward = (
            r_acceptance
            + w.w_gsnr      * r_gsnr
            + w.w_osnr      * r_osnr
            + w.w_distance  * r_distance
            + w.w_occupancy * r_occupancy
            - w.w_fragment  * r_fragment
        )

        return float(reward)

    # ──────────────────────────────────────────────────────────────────────────
    # Gymnasium API: render y close
    # ──────────────────────────────────────────────────────────────────────────

    def render(self) -> Optional[str]:
        """Renderiza el estado actual del entorno.

        En modo 'human', imprime un resumen por consola.

        Returns:
            String con el estado (si render_mode != 'human').
        """
        if self._current_demand is None:
            return None

        summary = self.metrics.get_summary()
        state_str = (
            f"\n{'═' * 60}\n"
            f"  Demanda actual: {self._current_demand.source} → "
            f"{self._current_demand.destination} @ {self._current_demand.bitrate:.0f} Gbps\n"
            f"  Paths disponibles: {len(self._current_paths)}\n"
            f"  Demandas procesadas: {self._episode_demands_processed}\n"
            f"  Blocking Probability: {summary['blocking_probability']:.4f}\n"
            f"  Utilización espectral: {summary['spectral_utilization']:.4f}\n"
            f"  Fragmentación: {summary['spectral_fragmentation']:.4f}\n"
            f"{'═' * 60}"
        )

        if self.render_mode == "human":
            print(state_str)
            return None
        return state_str

    def _preallocate_base_demands(self) -> None:
        """Carga y pre-asigna las demandas de Demanda_Base.csv en el espectro.
        
        Estas demandas actúan como tráfico de fondo fijo/continuo que no cambia
        en el tiempo. Se les asignan IDs negativos para evitar colisiones con las
        demandas del agente.
        """
        import csv
        import unicodedata
        import networkx as nx
        from src.config import DEMANDA_BASE_CSV
        
        if not DEMANDA_BASE_CSV.exists():
            logger.warning("Demanda_Base.csv no encontrado en %s. No se pre-asignará tráfico de fondo.", DEMANDA_BASE_CSV)
            return

        logger.info("Pre-asignando demandas base de fondo desde %s...", DEMANDA_BASE_CSV)
        
        g = self.topology.get_graph()
        
        def clean_str(s):
            if not s:
                return ""
            s = unicodedata.normalize('NFKD', s).encode('ASCII', 'ignore').decode('utf-8')
            s = s.lower().strip()
            for char in [".", ",", "(", ")", "-", "_", "/"]:
                s = s.replace(char, " ")
            return " ".join(s.split())

        # Crear mapeo de nombre limpio a nodos del grafo
        clean_to_nodes = {}
        for node in g.nodes:
            c = clean_str(node)
            clean_to_nodes.setdefault(c, []).append(node)

        # Mapeos personalizados
        custom_clean_map = {
            clean_str("media agua"): ["Villa Media Agua"],
            clean_str("paso de los libres"): ["Paso de Los Libres"],
            clean_str("v mercedes"): ["V. Mercedes"],
            clean_str("villa mercedes"): ["V. Mercedes"],
            clean_str("villa langostura"): ["Villa La Angostura"],
            clean_str("las heras"): ["Colonia Las Heras"],
            clean_str("jose de san martin"): ["J. de San Martin"],
            clean_str("nueve de julio"): ["9 De Julio"],
            clean_str("general alvear"): ["Gral. Alvear"],
            clean_str("bella vista"): ["Bellavista"],
            clean_str("mar del plata"): ["Mar Del Plata"],
            clean_str("aristobulo del valle"): ["Aristobulo del Valle"],
            clean_str("san antonio de areco"): ["San Antonio De Areco"],
            clean_str("esperanza"): ["Esperanza (StaCruz)"],
            clean_str("piedrabuena"): ["Luis Piedrabuena"],
            clean_str("san julian"): ["Puerto San Julian"],
            clean_str("tres lagos"): ["Tres lagos"],
            clean_str("cañada de gomez"): ["Cañada De Gomez"],
            clean_str("tucuman"): ["San Miguel de Tucuman"],
            clean_str("san nicolas"): ["San Nicolas de los Arroyos"],
            clean_str("bariloche"): ["San Carlos de Bariloche"],
        }
        for k, v in custom_clean_map.items():
            clean_to_nodes[k] = v

        def get_candidates(raw_name):
            c = clean_str(raw_name)
            matches = []
            if c in clean_to_nodes:
                matches.extend(clean_to_nodes[c])
            for node_c, nodes in clean_to_nodes.items():
                if node_c != c and (c in node_c or node_c in c):
                    matches.extend(nodes)
            return list(set(matches))

        with open(DEMANDA_BASE_CSV, encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for demand_id, row in enumerate(reader):
                row = {k.strip(): v.strip() for k, v in row.items() if k}
                try:
                    bitrate = float(row.get("Velocidad [Gbps]", 0.0))
                    qty = int(row.get("Cantidad de Enlaces", 1) or 1)
                    raw_ruta = row.get("Ruta", "")
                    if not raw_ruta:
                        continue
                        
                    raw_nodes = [n.strip() for n in raw_ruta.replace("->", "-").replace("→", "-").split("-") if n.strip()]
                    region = row.get("Region", "").strip()
                    
                    # Omitir La Paz en la región Centro
                    skip_indices = set()
                    for i, n in enumerate(raw_nodes):
                        if clean_str(n) == clean_str("La Paz") and region == "Centro":
                            skip_indices.add(i)
                    cleaned_raw_nodes = [n for i, n in enumerate(raw_nodes) if i not in skip_indices]
                    
                    # Obtener candidatos para cada paso
                    step_candidates = []
                    for n in cleaned_raw_nodes:
                        candidates = get_candidates(n)
                        if not candidates:
                            raise KeyError(f"No se encontró ningún nodo en el grafo para '{n}'")
                        step_candidates.append(candidates)
                        
                    # Encontrar la combinación que minimiza la distancia total
                    state = {'min_total_dist': float('inf'), 'best_sequence': []}
                    
                    def find_best_seq(curr_step, current_seq, current_dist):
                        if curr_step == len(step_candidates):
                            if current_dist < state['min_total_dist']:
                                state['min_total_dist'] = current_dist
                                state['best_sequence'] = list(current_seq)
                            return
                        for cand in step_candidates[curr_step]:
                            dist_increment = 0.0
                            if current_seq:
                                prev_node = current_seq[-1]
                                try:
                                    dist_increment = nx.shortest_path_length(g, prev_node, cand, weight='length_km')
                                except nx.NetworkXNoPath:
                                    dist_increment = 100000.0
                            find_best_seq(curr_step + 1, current_seq + [cand], current_dist + dist_increment)
                            
                    find_best_seq(0, [], 0.0)
                    
                    best_sequence = state['best_sequence']
                    if state['min_total_dist'] >= 100000.0:
                        raise ValueError(f"No se encontró un camino conectado para los nodos {cleaned_raw_nodes}")
                        
                    # Reconstruir el camino óptimo reparado
                    path = [best_sequence[0]]
                    for next_node in best_sequence[1:]:
                        curr_node = path[-1]
                        if g.has_edge(curr_node, next_node):
                            path.append(next_node)
                        else:
                            # Insertar el camino más corto entre ellos
                            shortest_p = self.topology.get_k_shortest_paths(curr_node, next_node, k=1)[0][0]
                            path.extend(shortest_p[1:])
                            
                    # Calcular longitud y saltos sobre el camino reparado
                    path_length_km = sum(self.topology.get_edge_length(u, v) for u, v in zip(path[:-1], path[1:]))
                    num_hops = len(path) - 1
                    num_slots = self.rsa._slots_for_bitrate(bitrate)
                    
                    # No calculamos GSNR ni OSNR para el tráfico de base (fijo)
                    gsnr_db, osnr_db = 0.0, 0.0
                    
                    # Asignar 'qty' portadoras
                    for q in range(qty):
                        available = self.spectrum.find_contiguous_blocks(path, num_slots)
                        if available:
                            start_slot = available[0][0]
                            success = self.spectrum.allocate_slots(
                                path=path,
                                start_slot=start_slot,
                                num_slots=num_slots,
                                demand_id=-(demand_id * 1000 + q + 1)
                            )
                            if success:
                                event = AssignmentEvent(
                                    demand_id=-(demand_id * 1000 + q + 1),
                                    accepted=True,
                                    path_length_km=path_length_km,
                                    gsnr_db=gsnr_db,
                                    osnr_db=osnr_db,
                                    num_hops=num_hops,
                                    bitrate_gbps=bitrate,
                                    start_slot=start_slot,
                                    num_slots=num_slots,
                                    path=path
                                )
                                self.base_events.append(event)
                            else:
                                logger.debug("Fallo atómico al pre-asignar canal %d de demanda base %d", q, demand_id)
                        else:
                            logger.debug("No hay slots libres para canal %d de demanda base %d (%s -> %s)", 
                                         q, demand_id, path[0], path[-1])
                            event = AssignmentEvent(
                                demand_id=-(demand_id * 1000 + q + 1),
                                accepted=False,
                                path_length_km=0.0,
                                gsnr_db=0.0,
                                osnr_db=0.0,
                                num_hops=0,
                                bitrate_gbps=bitrate,
                                start_slot=-1,
                                num_slots=0,
                                path=[path[0], path[-1]]
                            )
                            self.base_events.append(event)
                except Exception as exc:
                    logger.warning("Fila ignorada al pre-asignar demanda base %s — %s", row, exc)

    def close(self) -> None:
        """Cierra el entorno y libera recursos."""
        logger.info("REFEFOEnv cerrado.")
