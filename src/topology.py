"""
topology.py — Construcción y consulta del grafo de la red REFEFO.

Este módulo parsea el archivo GNPy (network_mashe.json) y construye un grafo
NetworkX con los ROADMs como nodos y las longitudes físicas como pesos.

Decisiones de diseño:
- Los "nodos" de la red lógica son los ROADMs (no los transceivers ni EDFAs).
- La longitud de un enlace es la suma de las longitudes de todas las fibras
  en el camino entre dos ROADMs adyacentes (BFS sobre las conexiones GNPy).
- El grafo es no dirigido (bidireccional) porque el archivo tiene los dos
  sentidos de cada enlace.
- Los nombres de los nodos se normalizan quitando el prefijo "roadm ".
"""

from __future__ import annotations

import json
import logging
import logging.config
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx

# ── Mapa de normalización de nombres de nodos ─────────────────────────────────
# Algunos nodos tienen nombres distintos entre network_mashe.json (JSON) y
# Demandas_REFEFO.csv (CSV). Este mapa convierte los nombres del CSV al nombre
# canónico del grafo (extraído del JSON vía roadm_uid → city).
NODE_NAME_MAP: dict[str, str] = {
    # Tildes / caracteres especiales
    "Alto Río Senguer":          "Alto Rio Senguer",
    "Río Mayo":                  "Rio Mayo",
    "Picún Leufú":               "Picun Leufu",
    "Epuyén":                    "Epuyen",
    # Nombres abreviados o variantes
    "Tucuman":                   "San Miguel de Tucuman",
    "San Nicolas":               "San Nicolas de los Arroyos",
    "Santa Rosa":                "Santa Rosa (LP)",
    "Villa Mercedes":            "V. Mercedes",
    "Villa Langostura":          "Villa La Angostura",
    "Las Heras":                 "Colonia Las Heras",
    "San Martín de los Andes":   "San Martin de los Andes",
    "José de San Martín":        "J. de San Martin",
    "Nueve De Julio":            "9 De Julio",
    "General Alvear":            "Gral. Alvear",
    "Bella Vista":               "Bellavista",
    "Mar del Plata":             "Mar Del Plata",
    "Aristobulo del valle":      "Aristobulo del Valle",
    "San Antonio de Areco":      "San Antonio De Areco",
    "Cañada de Gomez":           "Cañada De Gomez",
    "Bariloche":                 "San Carlos de Bariloche",
    "Esperanza":                 "Esperanza (StaCruz)",
    "Piedrabuena":               "Luis Piedrabuena",
    "San Julian":                "Puerto San Julian",
    "Tres Lagos":                "Tres lagos",
}

from src.config import LOGGING_CONFIG, NETWORK_JSON, ROUTING

logging.config.dictConfig(LOGGING_CONFIG)
logger = logging.getLogger("src.topology")


class TopologyManager:
    """Gestiona la topología de la red óptica REFEFO.

    Atributos:
        _graph: Grafo NetworkX no dirigido con los ROADMs como nodos.
            Cada arista tiene el atributo ``length_km`` con la longitud
            física total del enlace (suma de fibras intermedias).
        _node_names: Lista ordenada de nombres de nodos (ciudades).
        _node_index: Mapa nombre → índice entero (para el espacio de obs).
    """

    def __init__(self, network_json_path: Path | str = NETWORK_JSON) -> None:
        """Carga la topología desde el archivo JSON de GNPy.

        Args:
            network_json_path: Ruta al archivo network_mashe.json.
        """
        self._json_path = Path(network_json_path)
        self._graph: nx.Graph = nx.Graph()
        self._node_names: List[str] = []
        self._node_index: Dict[str, int] = {}
        self._load_topology()

    # ──────────────────────────────────────────────────────────────────────────
    # Carga y construcción del grafo
    # ──────────────────────────────────────────────────────────────────────────

    def _load_topology(self) -> None:
        """Lee el JSON de GNPy y construye el grafo NetworkX.

        El JSON tiene el formato::

            {
                "elements": [
                    {"uid": "roadm CiudadA", "type": "Roadm", "metadata": {...}},
                    {"uid": "fiber (A → B)-", "type": "Fiber", "params": {"length": 72.0}},
                    ...
                ],
                "connections": [
                    {"from_node": "roadm A", "to_node": "Edfa_booster_..."},
                    ...
                ]
            }

        El grafo lógico ROADM-a-ROADM se construye haciendo un BFS desde
        cada ROADM, acumulando la longitud de las fibras hasta llegar al
        próximo ROADM vecino.
        """
        logger.info("Cargando topología desde %s", self._json_path)

        with open(self._json_path, encoding="utf-8") as fh:
            data = json.load(fh)

        elements: List[dict] = data["elements"]
        connections: List[dict] = data["connections"]

        # ── 1. Indexar elementos por UID ──────────────────────────────────
        elem_by_uid: Dict[str, dict] = {e["uid"]: e for e in elements}

        # ── 2. Separar ROADMs y fibras ────────────────────────────────────
        roadm_uids: set[str] = {
            e["uid"] for e in elements if e.get("type") == "Roadm"
        }
        fiber_lengths: Dict[str, float] = {
            e["uid"]: e["params"]["length"]
            for e in elements
            if e.get("type") == "Fiber"
        }

        # ── 3. Construir grafo de adyacencia de conexiones ─────────────────
        # (incluye todos los tipos de elementos: roadm, edfa, fiber, trx)
        adjacency: Dict[str, List[str]] = defaultdict(list)
        for conn in connections:
            adjacency[conn["from_node"]].append(conn["to_node"])

        # ── 4. BFS desde cada ROADM para encontrar vecinos directos ───────
        roadm_edges: Dict[Tuple[str, str], float] = {}  # (A,B) → km

        for start_uid in roadm_uids:
            visited: set[str] = set()
            # Cola: (uid_actual, longitud_acumulada)
            queue: deque[Tuple[str, float]] = deque([(start_uid, 0.0)])

            while queue:
                current_uid, accum_length = queue.popleft()
                if current_uid in visited:
                    continue
                visited.add(current_uid)

                # Si llegamos a otro ROADM (distinto del inicial), es un vecino
                if current_uid in roadm_uids and current_uid != start_uid:
                    # Normalizar el par para que sea único
                    key = tuple(sorted([start_uid, current_uid]))
                    if key not in roadm_edges:
                        roadm_edges[key] = accum_length  # type: ignore[index]
                    # No continuamos el BFS más allá de este ROADM
                    continue

                # Avanzar por los vecinos; si el nodo actual es una fibra,
                # sumamos su longitud al acumulado
                fiber_len = fiber_lengths.get(current_uid, 0.0)
                for neighbor_uid in adjacency.get(current_uid, []):
                    if neighbor_uid not in visited:
                        queue.append((neighbor_uid, accum_length + fiber_len))

        # ── 5. Construir grafo NetworkX ───────────────────────────────────
        for (uid_a, uid_b), km in roadm_edges.items():
            # Quitar prefijo "roadm " para tener nombres de ciudades
            city_a = self._uid_to_city(uid_a)
            city_b = self._uid_to_city(uid_b)

            # Añadir atributos geográficos al nodo si no existen
            for uid, city in [(uid_a, city_a), (uid_b, city_b)]:
                if city not in self._graph:
                    meta = elem_by_uid[uid].get("metadata", {}).get("location", {})
                    self._graph.add_node(
                        city,
                        latitude=meta.get("latitude", 0.0),
                        longitude=meta.get("longitude", 0.0),
                        roadm_uid=uid,
                    )

            self._graph.add_edge(
                city_a,
                city_b,
                **{ROUTING.weight_attribute: km},
            )

        # ── 6. Construir índice de nodos ──────────────────────────────────
        self._node_names = sorted(self._graph.nodes())
        self._node_index = {name: idx for idx, name in enumerate(self._node_names)}

        logger.info(
            "Topología cargada: %d nodos, %d enlaces",
            self._graph.number_of_nodes(),
            self._graph.number_of_edges(),
        )

    @staticmethod
    def normalize_node_name(name: str) -> str:
        """Convierte un nombre de nodo del CSV al nombre canónico del grafo.

        Resuelve las 15 discrepancias entre Demandas_REFEFO.csv y network_mashe.json
        (tildes, abreviaciones, variantes regionales).

        Args:
            name: Nombre del nodo tal como aparece en el CSV.

        Returns:
            Nombre canónico del grafo, o el mismo nombre si no hay mapeo.
        """
        return NODE_NAME_MAP.get(name, name)

    @staticmethod
    def normalize_region_name(name: str) -> str:
        name_clean = name.strip()
        mapping = {
            "Cordoba": "Córdoba",
            "Tucuman": "Tucumán",
            "Neuquen": "Neuquén",
            "Rio Negro": "Río Negro",
            "Entre Rios": "Entre Ríos",
            "Santa Fe": "Santa Fe",
            "Buenos Aires": "Buenos Aires",
            "San Luis": "San Luis",
            "Mendoza": "Mendoza",
            "La Pampa": "La Pampa",
            "Chubut": "Chubut",
            "Santa Cruz": "Santa Cruz",
            "Tierra del Fuego": "Tierra del Fuego",
            "Corrientes": "Corrientes",
            "Misiones": "Misiones",
            "Chaco": "Chaco",
            "Formosa": "Formosa",
            "Santiago del Estero": "Santiago del Estero",
            "Catamarca": "Catamarca",
            "La Rioja": "La Rioja",
            "San Juan": "San Juan",
            "Salta": "Salta",
            "Jujuy": "Jujuy",
        }
        import unicodedata
        def strip_accents(s):
            return ''.join(c for c in unicodedata.normalize('NFD', s)
                          if unicodedata.category(c) != 'Mn')
        
        clean_stripped = strip_accents(name_clean).lower()
        for k, v in mapping.items():
            if strip_accents(k).lower() == clean_stripped:
                return v
        return name_clean

    @staticmethod
    def get_region_mappings(json_path: Path | str) -> Tuple[dict, dict]:
        """Obtiene la provincia real de Argentina de cada nodo y mapea de provincia a nodos."""
        from collections import defaultdict
        
        # Mapeo exacto de las 174 ciudades de la topología a sus provincias reales
        city_to_province = {
            # Buenos Aires
            "9 De Julio": "Buenos Aires", "Abasto": "Buenos Aires", "Algarrobo": "Buenos Aires",
            "Arrecifes": "Buenos Aires", "Azopardo": "Buenos Aires", "Azul": "Buenos Aires",
            "Bahia Blanca": "Buenos Aires", "Baradero": "Buenos Aires", "Benavidez": "Buenos Aires",
            "Bolivar": "Buenos Aires", "Bragado": "Buenos Aires", "CABA": "Buenos Aires",
            "Campana": "Buenos Aires", "Cañuelas": "Buenos Aires", "Chacabuco": "Buenos Aires",
            "Chascomus": "Buenos Aires", "Chivilcoy": "Buenos Aires", "Dolores": "Buenos Aires",
            "Exaltacion de la Cruz": "Buenos Aires", "Junin": "Buenos Aires", "La Plata": "Buenos Aires",
            "Las Armas": "Buenos Aires", "Las Toninas": "Buenos Aires", "Lujan": "Buenos Aires",
            "Mar Del Plata": "Buenos Aires", "Marcos Paz": "Buenos Aires", "Mercedes": "Buenos Aires",
            "Olavarria": "Buenos Aires", "Pehuajo": "Buenos Aires", "Pergamino": "Buenos Aires",
            "Pinamar": "Buenos Aires", "San Antonio De Areco": "Buenos Aires",
            "San Nicolas de los Arroyos": "Buenos Aires", "San Pedro BsAs": "Buenos Aires",
            "Tandil": "Buenos Aires", "Trenque Lauquen": "Buenos Aires", "Tres Arroyos": "Buenos Aires",
            "Vedia": "Buenos Aires", "Zarate": "Buenos Aires",
            # Catamarca
            "Belen": "Catamarca", "Catamarca": "Catamarca", "Santa Maria": "Catamarca",
            # Chaco
            "Presidencia Roque Saenz Peña": "Chaco", "Resistencia": "Chaco",
            # Chubut
            "Alto Rio Senguer": "Chubut", "Comodoro Rivadavia": "Chubut", "Epuyen": "Chubut",
            "Esquel": "Chubut", "J. de San Martin": "Chubut", "Puerto Madryn": "Chubut",
            "Rawson": "Chubut", "Rio Mayo": "Chubut", "Tecka": "Chubut", "Trelew": "Chubut",
            # Córdoba
            "Arroyito": "Córdoba", "Cordoba": "Córdoba", "Corralito": "Córdoba", "Chucul": "Córdoba",
            "Dean Funes": "Córdoba", "Hernando": "Córdoba", "Jesus Maria": "Córdoba", "La Falda": "Córdoba",
            "Leones": "Córdoba", "Manfredi": "Córdoba", "San Francisco": "Córdoba", "San Jose": "Córdoba",
            "San Marcos": "Córdoba", "Serrezuela": "Córdoba", "Villa Maria": "Córdoba",
            # Corrientes
            "Bellavista": "Corrientes", "Corrientes": "Corrientes", "Goya": "Corrientes",
            "Ituzaingo": "Corrientes", "Paso de Los Libres": "Corrientes",
            # Entre Ríos
            "Concepcion del Uruguay": "Entre Ríos", "Concordia": "Entre Ríos", "La Paz": "Entre Ríos",
            "Parana": "Entre Ríos",
            # Formosa
            "Clorinda": "Formosa", "Formosa": "Formosa", "Las Lomitas": "Formosa",
            # Jujuy
            "Humahuaca": "Jujuy", "La Quiaca": "Jujuy", "Lib Gral San Martin": "Jujuy",
            "San Pedro Jujuy": "Jujuy", "San Salvador de Jujuy": "Jujuy",
            # La Pampa
            "Santa Isabel": "La Pampa", "Victorica": "La Pampa", "Winifreda": "La Pampa",
            "Peru": "La Pampa", "Santa Rosa (LP)": "La Pampa",
            # La Rioja
            "Chilecito": "La Rioja", "La Rioja": "La Rioja", "Patquia": "La Rioja",
            # Mendoza
            "Gral. Alvear": "Mendoza", "Malargue": "Mendoza", "Mendoza": "Mendoza",
            "San Rafael": "Mendoza", "Santa Rosa (Mza)": "Mendoza", "Tunuyan": "Mendoza",
            "Villa Tulumaya": "Mendoza",
            # Misiones
            "Aristobulo del Valle": "Misiones", "Jardin America": "Misiones", "Posadas": "Misiones",
            "Puerto Iguazu": "Misiones",
            # Neuquén
            "Arroyito (Nqn)": "Neuquén", "Buta Ranquil": "Neuquén", "Chos Malal": "Neuquén",
            "Dina Huapi": "Neuquén", "Junin de los Andes": "Neuquén", "Neuquen": "Neuquén",
            "Picun Leufu": "Neuquén", "Piedra del Aguila": "Neuquén", "San Martin de los Andes": "Neuquén",
            "Villa La Angostura": "Neuquén", "Zapala": "Neuquén",
            # Río Negro
            "Aguada Cecilio": "Río Negro", "Catriel": "Río Negro", "Choele Choel": "Río Negro",
            "El Condor": "Río Negro", "El Foyel": "Río Negro", "General Conesa": "Río Negro",
            "General Roca": "Río Negro", "Rio Colorado": "Río Negro", "San Antonio Oeste": "Río Negro",
            "San Carlos de Bariloche": "Río Negro", "Sargento Vidal": "Río Negro",
            "Sierra Grande": "Río Negro", "Viedma": "Río Negro",
            # Salta
            "Cap Juan Page": "Salta", "Salta": "Salta", "Salvador Mazza": "Salta",
            "San Antonio de los Cobres": "Salta", "San Jose de Metan": "Salta", "Embarcacion": "Salta",
            # San Juan
            "San Jose de Jachal": "San Juan", "San Juan": "San Juan", "Villa Media Agua": "San Juan",
            # San Luis
            "San Luis": "San Luis", "V. Mercedes": "San Luis",
            # Santa Cruz
            "Bajo Caracoles": "Santa Cruz", "Caleta Olivia": "Santa Cruz", "Colonia Las Heras": "Santa Cruz",
            "El Calafate": "Santa Cruz", "Esperanza (StaCruz)": "Santa Cruz", "Gobernador Gregores": "Santa Cruz",
            "Jaramillo": "Santa Cruz", "Luis Piedrabuena": "Santa Cruz", "Perito Moreno": "Santa Cruz",
            "Pico Truncado": "Santa Cruz", "Puerto San Julian": "Santa Cruz", "Rio Gallegos": "Santa Cruz",
            "Tres lagos": "Santa Cruz",
            # Santa Fe
            "Cañada De Gomez": "Santa Fe", "Ceres": "Santa Fe", "Rafaela": "Santa Fe",
            "Rosario": "Santa Fe", "Rufino": "Santa Fe", "Santa Fe": "Santa Fe",
            "San Fabian": "Santa Fe", "Sunchales": "Santa Fe", "Tostado": "Santa Fe", "Vera": "Santa Fe",
            # Santiago del Estero
            "Añatuya": "Santiago del Estero", "Frias": "Santiago del Estero", "Santiago del Estero": "Santiago del Estero",
            # Tierra del Fuego
            "Estacion Cullen": "Tierra del Fuego", "Rio Grande": "Tierra del Fuego",
            "San Sebastian": "Tierra del Fuego", "Tolhuin": "Tierra del Fuego", "Usuahia": "Tierra del Fuego",
            # Tucumán
            "Choromoro": "Tucumán", "Concepcion": "Tucumán", "San Miguel de Tucuman": "Tucumán"
        }
        
        # Como fallback o validación, parseamos el JSON y normalizamos el nombre de la ciudad
        import json
        from pathlib import Path
        with open(Path(json_path), encoding="utf-8") as fh:
            data = json.load(fh)
            
        node_to_region = {}
        region_to_nodes = defaultdict(list)
        
        for elem in data.get("elements", []):
            if elem.get("type") == "Roadm":
                uid = elem.get("uid", "")
                if uid:
                    city = uid.removeprefix("roadm ").strip()
                    city_canonical = TopologyManager.normalize_node_name(city)
                    
                    # Buscar en nuestro mapeo de provincias, o caer en el JSON original si no se encuentra
                    province = city_to_province.get(city_canonical)
                    if not province:
                        loc = elem.get("metadata", {}).get("location", {})
                        region_raw = loc.get("region", "Otros")
                        province = TopologyManager.normalize_region_name(region_raw)
                        
                    node_to_region[city_canonical] = province
                    if city_canonical not in region_to_nodes[province]:
                        region_to_nodes[province].append(city_canonical)
                        
        return node_to_region, dict(region_to_nodes)

    @staticmethod
    def _uid_to_city(uid: str) -> str:
        """Extrae el nombre de la ciudad desde un UID GNPy.

        Ejemplo: ``"roadm San Rafael"`` → ``"San Rafael"``
        """
        return uid.removeprefix("roadm ").strip()

    # ──────────────────────────────────────────────────────────────────────────
    # API pública
    # ──────────────────────────────────────────────────────────────────────────

    def get_graph(self) -> nx.Graph:
        """Retorna el grafo NetworkX de la red.

        Returns:
            Grafo no dirigido con atributo ``length_km`` en cada arista.
        """
        return self._graph

    def get_node_names(self) -> List[str]:
        """Retorna la lista ordenada de nombres de nodos (ciudades)."""
        return list(self._node_names)

    def get_node_index(self, node: str) -> int:
        """Retorna el índice entero de un nodo (para el espacio de observación).

        Args:
            node: Nombre del nodo (ciudad).

        Returns:
            Índice entero del nodo.

        Raises:
            KeyError: Si el nodo no existe en el grafo.
        """
        if node not in self._node_index:
            raise KeyError(f"Nodo '{node}' no encontrado en el grafo.")
        return self._node_index[node]

    def get_k_shortest_paths(
        self,
        source: str,
        destination: str,
        k: int = ROUTING.k_paths,
    ) -> List[Tuple[List[str], float]]:
        """Calcula los K caminos más cortos entre origen y destino.

        Utiliza el algoritmo de Yen (k_shortest_paths de NetworkX) ponderado
        por la longitud física de los enlaces.

        Args:
            source: Nombre del nodo origen.
            destination: Nombre del nodo destino.
            k: Número de caminos a retornar.

        Returns:
            Lista de tuplas ``(path, length_km)`` ordenada de menor a mayor
            longitud. Puede tener menos de ``k`` elementos si no existen
            suficientes caminos simples.

        Raises:
            nx.NetworkXNoPath: Si no existe ningún camino entre origen y destino.
            KeyError: Si alguno de los nodos no existe.
        """
        if source not in self._graph:
            raise KeyError(f"Nodo origen '{source}' no encontrado.")
        if destination not in self._graph:
            raise KeyError(f"Nodo destino '{destination}' no encontrado.")

        try:
            # Yen's K-shortest simple paths (sin ciclos)
            generator = nx.shortest_simple_paths(
                self._graph,
                source,
                destination,
                weight=ROUTING.weight_attribute,
            )
            paths: List[Tuple[List[str], float]] = []
            for path in generator:
                if len(paths) >= k:
                    break
                length = sum(
                    self._graph[u][v][ROUTING.weight_attribute]
                    for u, v in zip(path[:-1], path[1:])
                )
                paths.append((path, length))

        except nx.NetworkXNoPath:
            logger.warning(
                "No existe camino entre '%s' y '%s'.", source, destination
            )
            return []

        logger.debug(
            "K=%d caminos de %s a %s: longitudes %s km",
            len(paths),
            source,
            destination,
            [f"{p[1]:.1f}" for p in paths],
        )
        return paths

    def get_edge_length(self, node_a: str, node_b: str) -> float:
        """Retorna la longitud en km de un enlace directo entre dos nodos.

        Args:
            node_a: Nombre del nodo A.
            node_b: Nombre del nodo B.

        Returns:
            Longitud del enlace en km.

        Raises:
            KeyError: Si no existe el enlace directo.
        """
        if not self._graph.has_edge(node_a, node_b):
            raise KeyError(f"No existe enlace directo entre '{node_a}' y '{node_b}'.")
        return self._graph[node_a][node_b][ROUTING.weight_attribute]

    def number_of_nodes(self) -> int:
        """Retorna el número de nodos en el grafo."""
        return self._graph.number_of_nodes()

    def number_of_edges(self) -> int:
        """Retorna el número de enlaces en el grafo."""
        return self._graph.number_of_edges()

    def neighbors(self, node: str) -> List[str]:
        """Retorna la lista de vecinos de un nodo.

        Args:
            node: Nombre del nodo.

        Returns:
            Lista de nombres de nodos vecinos.
        """
        return list(self._graph.neighbors(node))
