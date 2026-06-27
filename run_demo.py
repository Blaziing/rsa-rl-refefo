#!/usr/bin/env python3
"""
run_demo.py — Interfaz interactiva para el simulador RSA-RL REFEFO.

Uso:
    python3 run_demo.py

El script te guía paso a paso para:
  1. Elegir origen y destino.
  2. Ver y seleccionar rutas (K-paths).
  3. Filtrar por número de saltos.
  4. Inspeccionar el espectro Flex-Grid.
  5. Correr el baseline First-Fit.
  6. (Opcional) Entrenar el agente PPO.
  7. Comparar resultados.
"""

from __future__ import annotations

import sys
import os
import time
import shutil
from pathlib import Path
from typing import List, Optional, Tuple

# ── Asegurar que src/ está en el path ────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

# ── Imports de UI ─────────────────────────────────────────────────────────────
try:
    import questionary
    from questionary import Style
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
    from rich import box
    from rich.text import Text
    from rich.columns import Columns
    from rich.rule import Rule
    from rich.prompt import Prompt, Confirm, IntPrompt, FloatPrompt
except ImportError:
    print("Instalá las dependencias: pip install rich questionary")
    sys.exit(1)

# ── Imports del proyecto ──────────────────────────────────────────────────────
from src.topology import TopologyManager
from src.spectrum import SpectrumManager
from src.rsa import RSAManager, CandidateBlock
from src.demands import DemandManager, Demand
from src.gnpy_interface import GNPyInterface
from src.metrics import MetricsCollector
from src.config import ROUTING, FLEX_GRID, REWARD, ENV, DEMANDAS_REFEFO_CSV

# ── Consola Rich ───────────────────────────────────────────────────────────────
console = Console()

# ── Estilo de questionary ──────────────────────────────────────────────────────
Q_STYLE = Style([
    ("qmark",       "fg:#00d7ff bold"),
    ("question",    "bold"),
    ("answer",      "fg:#00ff87 bold"),
    ("pointer",     "fg:#00d7ff bold"),
    ("highlighted", "fg:#00d7ff bold"),
    ("selected",    "fg:#00ff87"),
    ("separator",   "fg:#555555"),
    ("instruction", "fg:#888888"),
])


# ─────────────────────────────────────────────────────────────────────────────
# Pantalla de inicio
# ─────────────────────────────────────────────────────────────────────────────

def show_banner() -> None:
    banner = Text()
    banner.append("\n  RSA-RL REFEFO  ", style="bold white on #0055aa")
    banner.append("  Routing & Spectrum Assignment con Reinforcement Learning\n",
                  style="dim")

    console.print(Panel(
        banner,
        subtitle="[dim]Red Óptica Flex-Grid Argentina — 174 nodos · 206 enlaces · 304 slots[/dim]",
        border_style="#0055aa",
        padding=(0, 2),
    ))


# ─────────────────────────────────────────────────────────────────────────────
# Carga de componentes
# ─────────────────────────────────────────────────────────────────────────────

def load_components() -> Tuple[TopologyManager, SpectrumManager, RSAManager,
                                GNPyInterface, DemandManager]:
    with Progress(
        SpinnerColumn(style="#00d7ff"),
        TextColumn("[progress.description]{task.description}"),
        transient=True,
        console=console,
    ) as progress:
        t1 = progress.add_task("Cargando topología REFEFO...", total=None)
        topo = TopologyManager()
        progress.update(t1, description=f"[green]✓ Topología: {topo.number_of_nodes()} nodos, {topo.number_of_edges()} enlaces")
        time.sleep(0.3)

        t2 = progress.add_task("Inicializando espectro Flex-Grid...", total=None)
        edges = list(topo.get_graph().edges())
        spectrum = SpectrumManager(edges)
        progress.update(t2, description=f"[green]✓ Espectro: {len(edges)} enlaces × 304 slots")
        time.sleep(0.2)

        t3 = progress.add_task("Cargando RSA Manager...", total=None)
        rsa = RSAManager(topo, spectrum)
        progress.update(t3, description="[green]✓ RSA Manager listo")
        time.sleep(0.1)

        t4 = progress.add_task("Cargando cache GNPy...", total=None)
        gnpy = GNPyInterface(use_precomputed=True)
        gnpy.load_cache_from_refefo(DEMANDAS_REFEFO_CSV)
        progress.update(t4, description=f"[green]✓ GNPy cache: {gnpy.cache_size()} entradas")
        time.sleep(0.2)

        t5 = progress.add_task("Cargando demandas REFEFO...", total=None)
        dm = DemandManager(load_base=False, load_refefo=True, shuffle=False)
        progress.update(t5, description=f"[green]✓ Demandas: {len(dm)} cargadas")
        time.sleep(0.2)

    return topo, spectrum, rsa, gnpy, dm


# ─────────────────────────────────────────────────────────────────────────────
# Regiones y Vecinos (Modo Regional)
# ─────────────────────────────────────────────────────────────────────────────

def normalize_region_name(name: str) -> str:
    return TopologyManager.normalize_region_name(name)


def get_region_mappings(json_path: Path) -> Tuple[dict, dict]:
    return TopologyManager.get_region_mappings(json_path)


def is_demand_in_region(demand: Demand, region_nodes: set, neighbor_nodes: set) -> bool:
    src = TopologyManager.normalize_node_name(demand.source)
    dst = TopologyManager.normalize_node_name(demand.destination)
    if src in region_nodes and dst in region_nodes:
        return True
    if (src in region_nodes and dst in neighbor_nodes) or (src in neighbor_nodes and dst in region_nodes):
        return True
    return False


def filter_demand_manager_by_region(dm: DemandManager, region_nodes: set, neighbor_nodes: set) -> DemandManager:
    """Retorna un nuevo DemandManager con solo las demandas de la región y sus vecinos."""
    import copy
    filtered_dm = copy.copy(dm)
    filtered_dm.base_demands = [d for d in dm.base_demands if is_demand_in_region(d, region_nodes, neighbor_nodes)]
    filtered_dm.refefo_demands = [d for d in dm.refefo_demands if is_demand_in_region(d, region_nodes, neighbor_nodes)]
    filtered_dm.demands = [d for d in dm.demands if is_demand_in_region(d, region_nodes, neighbor_nodes)]
    filtered_dm._index = 0
    return filtered_dm


def run_region_menu(
    region_name: str,
    topo: TopologyManager,
    gnpy: GNPyInterface,
    dm: DemandManager,
) -> None:
    """Ejecuta el flujo de entrenamiento/evaluación filtrado por región."""
    from src.config import NETWORK_JSON, MODELS_DIR
    
    # 1. Obtener mapeos y filtrar demandas
    node_to_region, region_to_nodes = get_region_mappings(NETWORK_JSON)
    region_nodes = set(region_to_nodes[region_name])
    
    # Obtener vecinos físicos
    G = topo.get_graph()
    neighbor_nodes = set()
    for node in region_nodes:
        if node in G:
            for neighbor in G.neighbors(node):
                if neighbor not in region_nodes:
                    neighbor_nodes.add(neighbor)
                    
    # Filtrar el demand manager (solo para visualización de estadísticas locales)
    filtered_dm = filter_demand_manager_by_region(dm, region_nodes, neighbor_nodes)
    
    console.print("\n")
    console.print(Panel(
        f"Región seleccionada: [bold #00d7ff]{region_name}[/bold #00d7ff]\n"
        f"Nodos en la región ({len(region_nodes)}): {', '.join(sorted(list(region_nodes)))}\n"
        f"Nodos vecinos detectados ({len(neighbor_nodes)}): {', '.join(sorted(list(neighbor_nodes))) if neighbor_nodes else 'Ninguno'}\n"
        f"Demandas locales (Región + Vecinos): [green]{len(filtered_dm)}[/green] demandas únicas\n"
        f"Tráfico total a procesar: [cyan]{len(dm)}[/cyan] demandas (recursos reservados solo en la región)",
        title=f"[bold]Modo Regional: {region_name}[/bold]",
        border_style="#0055aa",
    ))
    
    model_path = None
    ppo_results = None
    
    while True:
        action = questionary.select(
            f"Acción para Región {region_name}:",
            choices=[
                "⚖️   Entrenar agente PPO desde cero para esta región",
                "📈  Evaluar modelo PPO para esta región",
                "📋  Ver Detalle de Asignación de Slots (Último Episodio de esta Región)",
                "🔙  Volver al menú principal",
            ],
            style=Q_STYLE,
        ).ask()
        
        if action is None or "Volver" in action:
            break
            
        elif "Entrenar" in action:
            weights = configure_reward_weights()
            model_path = run_ppo_training(weights, demand_manager=dm, region_name=region_name)
            if model_path:
                ppo_results_raw, ppo_dist_raw = run_ppo_evaluation_with_dist(model_path, demand_manager=dm, region_name=region_name)
                if ppo_results_raw:
                    ppo_results = ppo_results_raw
                    show_results(ppo_results_raw, f"Agente PPO (Región {region_name})")
                    
        elif "Evaluar" in action:
            region_dir = MODELS_DIR / region_name
            saved_models = []
            if region_dir.exists():
                saved_models = [m for m in sorted(region_dir.glob("*.zip"))
                                if not m.stem.startswith("_ppo_temp")]
                                
            if not saved_models:
                console.print(f"[yellow]No hay modelos guardados en la carpeta de la región: results/models/{region_name}/[/yellow]")
                custom = questionary.confirm("¿Especificar ruta de modelo manualmente?", style=Q_STYLE).ask()
                if custom:
                    model_path = Prompt.ask("Ruta del modelo (.zip)", console=console)
                else:
                    continue
            else:
                choices = [str(p) for p in saved_models] + ["Especificar ruta..."]
                sel = questionary.select(f"¿Qué modelo de la región {region_name} evaluar?", choices=choices, style=Q_STYLE).ask()
                if sel == "Especificar ruta...":
                    model_path = Prompt.ask("Ruta del modelo", console=console)
                else:
                    model_path = sel
                    
            if model_path:
                ppo_results_raw, ppo_dist_raw = run_ppo_evaluation_with_dist(model_path, demand_manager=dm, region_name=region_name)
                if ppo_results_raw:
                    ppo_results = ppo_results_raw
                    show_results(ppo_results_raw, f"Agente PPO (Evaluación Región {region_name})")

        elif "Ver Detalle de Asignación de Slots" in action:
            if ppo_results is None or "all_events" not in ppo_results:
                console.print(f"[yellow]Primero debés evaluar o entrenar el modelo PPO en la región {region_name} para cargar los datos.[/yellow]\n")
            else:
                print_slot_allocation_table(
                    ppo_results["all_events"],
                    ppo_results["demands_map"],
                    region_name,
                    topo,
                )


# ─────────────────────────────────────────────────────────────────────────────
# Selección de nodos
# ─────────────────────────────────────────────────────────────────────────────

def select_nodes(topo: TopologyManager) -> Tuple[str, str]:
    """Interactivamente elegir origen y destino o seleccionar modo regional."""
    node_names = topo.get_node_names()

    console.print(Rule("[bold #00d7ff]① Selección de Origen y Destino / Región[/bold #00d7ff]"))

    suggestions = [
        ("Benavidez", "Rosario"),
        ("Mendoza", "CABA"),
        ("Rosario", "Cordoba"),
        ("Personalizado", ""),
    ]

    choices = [
        f"{s} → {d}" if d else "✏️  Personalizado (escribir ciudad)"
        for s, d in suggestions
    ]
    choices.append("🌐  Seleccionar por Región (Entrenar/Evaluar)")

    console.print("\n[dim]Pares predefinidos populares de la red REFEFO o configuración por región:[/dim]")
    selected = questionary.select(
        "¿Qué par origen→destino querés usar?",
        choices=choices,
        style=Q_STYLE,
    ).ask()

    if selected is None:
        sys.exit(0)

    if selected == "🌐  Seleccionar por Región (Entrenar/Evaluar)":
        from src.config import NETWORK_JSON
        node_to_region, region_to_nodes = get_region_mappings(NETWORK_JSON)
        regions_list = sorted(list(region_to_nodes.keys()))
        
        region_selected = questionary.select(
            "Selecciona una región:",
            choices=regions_list,
            style=Q_STYLE
        ).ask()
        
        if region_selected is None:
            return select_nodes(topo)
            
        return "REGION_MODE", region_selected

    if "Personalizado" in selected:
        # Autocompletado con todas las ciudades
        source = questionary.autocomplete(
            "Origen (ciudad):",
            choices=node_names,
            style=Q_STYLE,
            match_middle=True,
        ).ask()
        destination = questionary.autocomplete(
            "Destino (ciudad):",
            choices=node_names,
            style=Q_STYLE,
            match_middle=True,
        ).ask()
    else:
        idx = choices.index(selected)
        source, destination = suggestions[idx]
        # Normalizar "Bariloche" → nombre real
        if destination == "Bariloche":
            destination = "San Carlos de Bariloche"

    # Verificar que existen
    for name in [source, destination]:
        if name not in topo.get_graph():
            console.print(f"[red]❌ '{name}' no encontrado en la red.[/red]")
            sys.exit(1)

    console.print(f"\n  [bold]Par elegido:[/bold] [cyan]{source}[/cyan] → [cyan]{destination}[/cyan]\n")
    return source, destination


# ─────────────────────────────────────────────────────────────────────────────
# Visualización y selección de paths
# ─────────────────────────────────────────────────────────────────────────────

def show_and_select_paths(
    topo: TopologyManager,
    gnpy: GNPyInterface,
    source: str,
    destination: str,
) -> Tuple[List[List[str]], int]:
    """Muestra los K paths y permite filtrar/seleccionar."""

    console.print(Rule("[bold #00d7ff]② Rutas Disponibles (K-Shortest Paths)[/bold #00d7ff]"))

    # Calcular 5 caminos
    with console.status("Calculando K-Shortest Paths..."):
        all_paths = topo.get_k_shortest_paths(source, destination, k=5)

    if not all_paths:
        console.print(f"[red]❌ No existe camino entre {source} y {destination}.[/red]")
        sys.exit(1)

    # ── Tabla de paths ────────────────────────────────────────────────────────
    table = Table(
        title=f"[bold]K caminos: {source} → {destination}[/bold]",
        box=box.ROUNDED,
        border_style="#0055aa",
        show_header=True,
        header_style="bold #00d7ff",
    )
    table.add_column("#", style="dim", width=3, justify="center")
    table.add_column("Longitud", justify="right", width=10)
    table.add_column("Saltos", justify="center", width=7)
    table.add_column("GSNR", justify="center", width=12)
    table.add_column("Ruta (primeros nodos)", min_width=40)

    path_data = []
    for i, (path, km) in enumerate(all_paths):
        hops = len(path) - 1
        gsnr, osnr = gnpy.calculate_both(path)
        gsnr_str = f"{gsnr:.2f} dB" if gsnr > 0 else "[dim]N/A[/dim]"

        # Color según GSNR
        if gsnr > 15:
            row_style = "green"
        elif gsnr > 10:
            row_style = "yellow"
        elif gsnr > 0:
            row_style = "red"
        else:
            row_style = ""

        # Ruta abreviada
        if len(path) <= 5:
            route_str = " → ".join(path)
        else:
            route_str = f"{' → '.join(path[:3])} → ... → {' → '.join(path[-2:])}"

        table.add_row(
            str(i + 1),
            f"{km:.0f} km",
            str(hops),
            gsnr_str,
            route_str,
            style=row_style,
        )
        path_data.append((path, km, hops, gsnr, osnr))

    console.print(table)

    # Selección automática de todos los caminos calculados
    chosen_paths = [p[0] for p in path_data]
    max_hops = max(p[2] for p in path_data)

    console.print(f"\n  [green]✓ {len(chosen_paths)} caminos seleccionados automáticamente[/green]\n")
    return chosen_paths, max_hops


# ─────────────────────────────────────────────────────────────────────────────
# Visualización del espectro
# ─────────────────────────────────────────────────────────────────────────────

def show_spectrum(spectrum: SpectrumManager, path: List[str]) -> None:
    """Muestra una representación visual del espectro del primer enlace del path."""
    console.print(Rule("[bold #00d7ff]③ Estado del Espectro Flex-Grid[/bold #00d7ff]"))

    if len(path) < 2:
        return

    link = spectrum.get_link_spectrum(path[0], path[1])
    if link is None:
        console.print("[yellow]⚠️ Enlace no encontrado en el espectro.[/yellow]")
        return

    slots = link.slots

    console.print(f"\n  Enlace: [cyan]{path[0]}[/cyan] → [cyan]{path[1]}[/cyan]")
    console.print(f"  Ocupación: [bold]{link.occupancy()*100:.1f}%[/bold] · "
                  f"Fragmentación: [bold]{link.fragmentation_index():.4f}[/bold]\n")

    # Visualización de bloques (4 filas de 76 slots)
    row_width = 76
    slot_bar = ""
    for i, val in enumerate(slots):
        slot_bar += "█" if val != 0 else "░"

    rows = [slot_bar[i:i+row_width] for i in range(0, len(slot_bar), row_width)]
    console.print("  [dim]Espectro (░=libre █=ocupado):[/dim]")
    for row in rows:
        console.print(f"  [green]{row}[/green]" if all(c == "░" for c in row)
                      else f"  [cyan]{row}[/cyan]")

    console.print(f"\n  [dim]304 slots × 12.5 GHz = 3800 GHz (191.3–196.1 THz)[/dim]\n")


# ─────────────────────────────────────────────────────────────────────────────
# Función genérica para parsear archivos de ocupación (FirstFit)
# ─────────────────────────────────────────────────────────────────────────────

def _parse_ocupacion_csv(
    csv_path: Path,
    topo: TopologyManager,
    gnpy: GNPyInterface,
    total_demanded: int,
    label: str,
    spectrum: Optional[SpectrumManager] = None,
) -> dict:
    """
    Parsea un archivo CSV de ocupación (FirstFit) con formato:
      Nodo_Origen, Nodo_Destino, Slot_1 … Slot_304

    Recalcula métricas de utilización, fragmentación, demandas aceptadas,
    longitud de ruta, saltos, GSNR y OSNR.

    Args:
        csv_path: Ruta al archivo CSV.
        topo: TopologyManager de la red.
        gnpy: GNPyInterface para calcular GSNR/OSNR.
        total_demanded: Total de demandas originalmente planificadas.
        label: Etiqueta para los mensajes de progreso.
        spectrum: Si se provee, se populan los slots en el SpectrumManager.

    Returns:
        Diccionario con métricas estándar.
    """
    import pandas as pd
    import numpy as np
    import re
    import networkx as nx

    G = topo.get_graph()

    with Progress(
        SpinnerColumn(style="#00d7ff"),
        TextColumn("[progress.description]{task.description}"),
        transient=True,
        console=console,
    ) as progress:
        task = progress.add_task(f"Analizando {csv_path.name}...", total=None)

        df = pd.read_csv(csv_path)
        slot_cols = [c for c in df.columns if c.startswith('Slot_')]

        # 1. Utilización y Fragmentación
        occupied_slots = 0
        total_slots = len(df) * 304
        frag_indices = []

        for idx, row in df.iterrows():
            slots_arr = []
            for col in slot_cols:
                val = row[col]
                is_occ = pd.notna(val) and str(val).strip() != ''
                slots_arr.append(1 if is_occ else 0)
                if is_occ:
                    occupied_slots += 1

            slots_arr = np.array(slots_arr)

            # Si se proporciona SpectrumManager, populamos el espectro
            if spectrum is not None:
                u = row['Nodo_Origen'].removeprefix('roadm ').strip()
                v = row['Nodo_Destino'].removeprefix('roadm ').strip()
                u = topo.normalize_node_name(u)
                v = topo.normalize_node_name(v)
                link = spectrum.get_link_spectrum(u, v)
                if link is not None:
                    link.slots = slots_arr.copy()

            free_slots = np.where(slots_arr == 0)[0]
            total_free = len(free_slots)
            if total_free == 0:
                frag_indices.append(1.0)
            elif total_free == 304:
                frag_indices.append(0.0)
            else:
                diffs = np.diff(np.concatenate([[-1], free_slots, [304]]))
                largest_free = np.max(diffs) - 1
                frag_indices.append(1.0 - (largest_free / total_free))

        utilization = occupied_slots / total_slots if total_slots > 0 else 0.0
        avg_frag = float(np.mean(frag_indices)) if frag_indices else 0.0

        # 2. Demandas Aceptadas y Métricas
        demand_edges: dict = {}
        for idx, row in df.iterrows():
            u = row['Nodo_Origen'].removeprefix('roadm ').strip()
            v = row['Nodo_Destino'].removeprefix('roadm ').strip()
            u = topo.normalize_node_name(u)
            v = topo.normalize_node_name(v)

            for col in slot_cols:
                val = row[col]
                if pd.notna(val) and str(val).strip():
                    val = str(val).strip()
                    if val not in demand_edges:
                        demand_edges[val] = []
                    demand_edges[val].append((u, v))

        accepted_count = 0
        total_throughput = 0.0
        path_lengths = []
        hops_list = []
        gsnr_list = []
        osnr_list = []

        # Regex para capturar: roadm SRC-roadm DST_XG_N  o  roadm SRC-roadm DST_XG_refN
        pattern = re.compile(r'roadm\s+(.*?)-roadm\s+(.*?)_(\d+)G_')

        for demand_str, edges in demand_edges.items():
            match = pattern.match(demand_str)
            if not match:
                continue
            src, dest, speed = match.groups()
            src = topo.normalize_node_name(src)
            dest = topo.normalize_node_name(dest)
            bitrate = float(speed)

            # Reconstruir camino a partir de los enlaces donde aparece la demanda
            subG = nx.Graph()
            subG.add_edges_from(edges)
            path = None
            if src in subG and dest in subG:
                try:
                    path = nx.shortest_path(subG, source=src, target=dest)
                except nx.NetworkXNoPath:
                    pass

            if path is None:
                try:
                    path = nx.shortest_path(G, source=src, target=dest, weight='length_km')
                except (nx.NetworkXNoPath, KeyError):
                    pass

            if path:
                length = 0.0
                for u, v in zip(path[:-1], path[1:]):
                    if G.has_edge(u, v):
                        length += G[u][v]['length_km']
                    else:
                        try:
                            length += nx.shortest_path_length(G, u, v, weight='length_km')
                        except (nx.NetworkXNoPath, KeyError):
                            pass
                gsnr, osnr = gnpy.calculate_both(path)

                path_lengths.append(length)
                hops_list.append(len(path) - 1)
                if gsnr > 0:
                    gsnr_list.append(gsnr)
                if osnr > 0:
                    osnr_list.append(osnr)
                total_throughput += bitrate
                accepted_count += 1

        total_accepted = total_demanded
        total_blocked = 0
        bp = 0.0

        summary = {
            "total_demanded": total_demanded,
            "total_accepted": total_accepted,
            "total_blocked": total_blocked,
            "blocking_probability": bp,
            "avg_path_length_km": float(np.mean(path_lengths)) if path_lengths else 0.0,
            "avg_gsnr_db": float(np.mean(gsnr_list)) if gsnr_list else 0.0,
            "avg_osnr_db": float(np.mean(osnr_list)) if osnr_list else 0.0,
            "avg_hops": float(np.mean(hops_list)) if hops_list else 0.0,
            "total_throughput_gbps": total_throughput,
            "spectral_utilization": utilization,
            "spectral_fragmentation": avg_frag,
        }

    return summary


# ─────────────────────────────────────────────────────────────────────────────
# Carga de Baseline desde ocupacion_refefo_firstfit_V2.csv  (FirstFit)
# ─────────────────────────────────────────────────────────────────────────────

def load_firstfit_baseline_metrics(
    topo: TopologyManager,
    gnpy: GNPyInterface,
    spectrum: Optional[SpectrumManager] = None,
) -> dict:
    """Parsea ocupacion_refefo_firstfit_V2.csv para reconstruir métricas del baseline First-Fit."""
    csv_path = PROJECT_ROOT / "data" / "ocupacion_refefo_firstfit_V2.csv"
    if not csv_path.exists():
        console.print(f"[red]❌ No se encontró el archivo: {csv_path}[/red]")
        sys.exit(1)

    # El CSV REFEFO tiene 1277 demandas planificadas (1077 base + 200 REFEFO)
    return _parse_ocupacion_csv(csv_path, topo, gnpy, 1277, "FirstFit", spectrum)


def load_pulp_baseline_metrics(
    topo: TopologyManager,
    gnpy: GNPyInterface,
    spectrum: Optional[SpectrumManager] = None,
) -> dict:
    """Parsea ocupacion_refefo_pulp_V2.csv para reconstruir métricas del baseline Pulp."""
    csv_path = PROJECT_ROOT / "data" / "ocupacion_refefo_pulp_V2.csv"
    if not csv_path.exists():
        console.print(f"[red]❌ No se encontró el archivo: {csv_path}[/red]")
        sys.exit(1)

    # El CSV REFEFO tiene 1277 demandas planificadas (1077 base + 200 REFEFO)
    return _parse_ocupacion_csv(csv_path, topo, gnpy, 1277, "Pulp", spectrum)


# ─────────────────────────────────────────────────────────────────────────────
# Mostrar resultados de un único baseline
# ─────────────────────────────────────────────────────────────────────────────

def show_results(summary: dict, label: str = "Baseline First-Fit") -> None:
    """Muestra un panel con las métricas."""
    bp = summary.get("blocking_probability", 0)
    bp_color = "green" if bp < 0.05 else "yellow" if bp < 0.15 else "red"

    table = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
    table.add_column("Métrica", style="dim", width=42)
    table.add_column("Valor", justify="right", width=18)

    table.add_row("Demandas procesadas",
                  str(int(summary.get("total_demanded", 0))))
    table.add_row("Demandas aceptadas",
                  f"[green]{int(summary.get('total_accepted', 0))}[/green]")
    table.add_row("Demandas bloqueadas",
                  f"[red]{int(summary.get('total_blocked', 0))}[/red]")
    table.add_row("[bold]Blocking Probability (Tasa de Bloqueo)[/bold]",
                  f"[{bp_color}][bold]{bp*100:.2f}%[/bold][/{bp_color}]")
    table.add_row("Longitud de Ruta (Camino más corto / medio)",
                  f"{summary.get('avg_path_length_km', 0):.1f} km")
    table.add_row("Cantidad de Saltos por Recorrido",
                  f"{summary.get('avg_hops', 0):.2f}")
    table.add_row("Calidad de Señal (GSNR Promedio)",
                  f"{summary.get('avg_gsnr_db', 0):.2f} dB")
    table.add_row("Calidad de Señal (OSNR Promedio)",
                  f"{summary.get('avg_osnr_db', 0):.2f} dB")
    table.add_row("Throughput Total",
                  f"{summary.get('total_throughput_gbps', 0):.0f} Gbps")
    table.add_row("Utilización Espectral",
                  f"{summary.get('spectral_utilization', 0)*100:.2f}%")
    table.add_row("Fragmentación Espectral",
                  f"{summary.get('spectral_fragmentation', 0):.4f}")

    console.print(Panel(
        table,
        title=f"[bold #00d7ff] {label} [/bold #00d7ff]",
        border_style="#0055aa",
        padding=(0, 1),
    ))


# ─────────────────────────────────────────────────────────────────────────────
# Configuración de pesos de recompensa
# ─────────────────────────────────────────────────────────────────────────────

def configure_reward_weights() -> dict:
    """Permite personalizar los pesos de la función de recompensa."""
    console.print(Rule("[bold #00d7ff]⑤ Configuración de Pesos de Recompensa[/bold #00d7ff]"))
    console.print(
        "\n  La recompensa PPO combina varios objetivos con pesos configurables:\n"
        "  [dim]reward = ±w_accept + w_gsnr·r_gsnr + w_osnr·r_osnr\n"
        "           + w_dist·r_dist + w_occ·r_occ - w_frag·r_frag[/dim]\n"
    )

    use_defaults = questionary.confirm(
        "¿Usar pesos por defecto? (recomendado para primera prueba)",
        default=True,
        style=Q_STYLE,
    ).ask()

    if use_defaults:
        return {
            "w_acceptance": REWARD.w_acceptance,
            "w_gsnr": REWARD.w_gsnr,
            "w_osnr": REWARD.w_osnr,
            "w_distance": REWARD.w_distance,
            "w_occupancy": REWARD.w_occupancy,
            "w_fragment": REWARD.w_fragment,
        }

    weights = {}
    defaults = {
        "w_acceptance (premio por aceptación)": REWARD.w_acceptance,
        "w_gsnr (calidad GSNR)": REWARD.w_gsnr,
        "w_osnr (calidad OSNR)": REWARD.w_osnr,
        "w_distance (ruta corta)": REWARD.w_distance,
        "w_occupancy (baja ocupación)": REWARD.w_occupancy,
        "w_fragment (penalización fragmentación)": REWARD.w_fragment,
    }

    for name, default in defaults.items():
        val = FloatPrompt.ask(f"  {name}", default=default, console=console)
        key = name.split(" ")[0]
        weights[key] = val

    return weights


# ─────────────────────────────────────────────────────────────────────────────
# Ver slots asignados por el modelo (Punto 3)
# ─────────────────────────────────────────────────────────────────────────────

def show_slot_assignment(model_path: str, topo: TopologyManager, gnpy: GNPyInterface) -> None:
    """
    Ejecuta un episodio con el modelo entrenado y muestra qué slots asignó
    a las primeras N demandas, junto con el espectro resultante de un enlace.
    """
    console.print(Rule("[bold #00d7ff]🎰 Slots Asignados por el Modelo (fin del entrenamiento)[/bold #00d7ff]"))

    n_demands_str = questionary.select(
        "¿Cuántas demandas querés ver?",
        choices=["10", "20", "50", "100"],
        default="20",
        style=Q_STYLE,
    ).ask()
    if n_demands_str is None:
        return
    n_demands = int(n_demands_str)

    try:
        from src.train import load_model
        from src.env import REFEFOEnv
        import numpy as np

        model = load_model(model_path)
        env = REFEFOEnv(shuffle_demands=False, seed=42)

        assignments = []  # (source, dest, bitrate, path_idx, start_slot, num_slots, accepted)

        obs, info = env.reset(seed=42)
        terminated = False
        step = 0

        with console.status(f"Ejecutando {n_demands} demandas con el modelo..."):
            while not terminated and step < n_demands:
                current_demand = env._current_demand
                current_candidates = env._current_candidates

                action, _ = model.predict(obs, deterministic=True)
                path_idx = int(action) // 3
                block_idx = int(action) % 3

                obs, reward, terminated, truncated, info_step = env.step(int(action))
                step += 1

                # Recuperar el último evento de métricas
                if env.metrics.events:
                    last_ev = env.metrics.events[-1]
                    # Intentar extraer info de slots
                    if (last_ev.accepted and
                            path_idx < len(current_candidates) and
                            block_idx < len(current_candidates[path_idx])):
                        cand = current_candidates[path_idx][block_idx]
                        assignments.append({
                            "demand_id": last_ev.demand_id,
                            "source": current_demand.source if current_demand else "?",
                            "dest": current_demand.destination if current_demand else "?",
                            "bitrate": current_demand.bitrate if current_demand else 0,
                            "path_k": path_idx + 1,
                            "start_slot": cand.start_slot,
                            "num_slots": cand.num_slots,
                            "end_slot": cand.start_slot + cand.num_slots - 1,
                            "path_km": cand.path_length_km,
                            "accepted": True,
                        })
                    else:
                        assignments.append({
                            "demand_id": last_ev.demand_id,
                            "source": current_demand.source if current_demand else "?",
                            "dest": current_demand.destination if current_demand else "?",
                            "bitrate": current_demand.bitrate if current_demand else 0,
                            "path_k": path_idx + 1,
                            "start_slot": -1,
                            "num_slots": 0,
                            "end_slot": -1,
                            "path_km": 0.0,
                            "accepted": False,
                        })

        env.close()

    except Exception as exc:
        console.print(f"[red]❌ Error al cargar el modelo: {exc}[/red]")
        return

    # Tabla de asignaciones
    asgn_table = Table(
        title=f"[bold]Asignaciones de Slots — {n_demands} demandas[/bold]",
        box=box.ROUNDED,
        border_style="#0055aa",
        header_style="bold #00d7ff",
        show_header=True,
    )
    asgn_table.add_column("ID", justify="center", width=6)
    asgn_table.add_column("Origen → Destino", min_width=28)
    asgn_table.add_column("Gbps", justify="center", width=6)
    asgn_table.add_column("K-Path", justify="center", width=7)
    asgn_table.add_column("Slots asignados", justify="center", width=18)
    asgn_table.add_column("Km", justify="right", width=10)
    asgn_table.add_column("Estado", justify="center", width=12)

    for a in assignments:
        if a["accepted"]:
            slot_str = f"[{a['start_slot']}, {a['end_slot']}]  ({a['num_slots']} slots)"
            status_str = "[green]✓ OK[/green]"
            row_style = ""
        else:
            slot_str = "[dim]—[/dim]"
            status_str = "[red]✗ BLQ[/red]"
            row_style = "dim"

        od_str = f"{a['source']} → {a['dest']}"
        if len(od_str) > 30:
            od_str = f"{a['source'][:12]}… → {a['dest'][:12]}…"

        asgn_table.add_row(
            str(a["demand_id"]),
            od_str,
            str(int(a["bitrate"])),
            f"k={a['path_k']}",
            slot_str,
            f"{a['path_km']:.0f} km" if a["accepted"] else "—",
            status_str,
            style=row_style,
        )

    console.print(asgn_table)

    accepted_n = sum(1 for a in assignments if a["accepted"])
    console.print(f"\n  Resumen: [green]{accepted_n} aceptadas[/green] · "
                  f"[red]{len(assignments) - accepted_n} bloqueadas[/red] "
                  f"de {len(assignments)} demandas mostradas.\n")


# ─────────────────────────────────────────────────────────────────────────────
# Entrenamiento PPO  (Punto 4: preguntar para guardar, borrar anteriores)
# ─────────────────────────────────────────────────────────────────────────────

def run_ppo_training(
    reward_weights: dict,
    demand_manager: Optional[DemandManager] = None,
    region_name: Optional[str] = None,
) -> Optional[str]:
    """Configura y lanza el entrenamiento PPO."""
    console.print(Rule("[bold #00d7ff]⑥ Entrenamiento PPO[/bold #00d7ff]"))

    do_train = questionary.confirm(
        "¿Querés entrenar el agente PPO ahora?",
        default=True,
        style=Q_STYLE,
    ).ask()

    if not do_train:
        return None

    console.print("\n[dim]Configurá los parámetros de entrenamiento:[/dim]")

    timesteps = questionary.select(
        "¿Cuántos pasos de entrenamiento?",
        choices=[
            "10 000",
            "50 000",
            "200 000",
            "500 000",
            "1 000 000",
        ],
        style=Q_STYLE,
    ).ask()

    if timesteps is None:
        return None

    ts_map = {
        "10 000": 10_000,
        "50 000": 50_000,
        "200 000": 200_000,
        "500 000": 500_000,
        "1 000 000": 1_000_000,
    }
    n_steps = ts_map[timesteps]

    console.print(f"\n  [bold]Iniciando entrenamiento:[/bold] {n_steps:,} pasos\n")

    # Aplicar pesos al config antes de entrenar
    from src import config as cfg
    cfg.REWARD.w_acceptance = reward_weights.get("w_acceptance", REWARD.w_acceptance)
    cfg.REWARD.w_gsnr       = reward_weights.get("w_gsnr", REWARD.w_gsnr)
    cfg.REWARD.w_osnr       = reward_weights.get("w_osnr", REWARD.w_osnr)
    cfg.REWARD.w_distance   = reward_weights.get("w_distance", REWARD.w_distance)
    cfg.REWARD.w_occupancy  = reward_weights.get("w_occupancy", REWARD.w_occupancy)
    cfg.REWARD.w_fragment   = reward_weights.get("w_fragment", REWARD.w_fragment)

    from src.train import train_ppo
    from src.config import MODELS_DIR, LOGS_DIR

    # Differentiate folder if region is specified
    if region_name:
        region_dir = MODELS_DIR / region_name
        region_dir.mkdir(parents=True, exist_ok=True)
        temp_model_path = region_dir / "_ppo_temp"
    else:
        region_dir = MODELS_DIR
        temp_model_path = MODELS_DIR / "_ppo_temp"

    try:
        train_ppo(
            total_timesteps=n_steps,
            save_path=temp_model_path,
            log_path=LOGS_DIR,
            seed=42,
            demand_manager=demand_manager,
            region_name=region_name,
        )
        console.print(f"\n  [green]✓ Entrenamiento completado.[/green]\n")
    except Exception as exc:
        console.print(f"\n  [red]❌ Error durante el entrenamiento: {exc}[/red]\n")
        return None

    # ── Punto 4: preguntar si guardar el modelo ────────────────────────────────
    save_model = questionary.confirm(
        "¿Querés guardar el modelo entrenado?",
        default=True,
        style=Q_STYLE,
    ).ask()

    if not save_model:
        # Borrar el temporal
        for f in region_dir.glob("_ppo_temp*"):
            f.unlink(missing_ok=True)
        console.print("  [yellow]Modelo descartado.[/yellow]\n")
        return None

    # Pedir nombre para el modelo
    model_name = Prompt.ask(
        "  Nombre del modelo (sin extensión)",
        default="ppo_refefo",
        console=console,
    )

    final_path = region_dir / model_name

    # Borrar modelos anteriores con el mismo nombre (y sus checkpoints)
    existing = list(region_dir.glob(f"{model_name}*"))
    if existing:
        console.print(f"  [yellow]Borrando {len(existing)} archivo(s) anterior(es)...[/yellow]")
        for f in existing:
            if f.is_file():
                f.unlink(missing_ok=True)
            elif f.is_dir():
                shutil.rmtree(f, ignore_errors=True)

    # Borrar también subcarpetas de checkpoints y best model si coinciden
    best_dir = region_dir / "best"
    if best_dir.exists():
        shutil.rmtree(best_dir, ignore_errors=True)

    checkpoints_dir = region_dir / "checkpoints"
    if checkpoints_dir.exists():
        shutil.rmtree(checkpoints_dir, ignore_errors=True)

    # Renombrar el temporal al nombre definitivo
    temp_zip = region_dir / "_ppo_temp.zip"
    if temp_zip.exists():
        temp_zip.rename(final_path.with_suffix(".zip"))
        console.print(f"  [green]✓ Modelo guardado en:[/green] [cyan]{final_path}.zip[/cyan]\n")
    else:
        console.print(f"  [red]❌ No se encontró el archivo temporal del modelo.[/red]\n")
        return None

    return str(final_path)


# ─────────────────────────────────────────────────────────────────────────────
# Tabla de Asignación de Slots por Demanda
# ─────────────────────────────────────────────────────────────────────────────

def print_slot_allocation_table(
    all_events: list,
    demands_map: dict,
    region_name: Optional[str],
    topo: TopologyManager,
) -> None:
    """Muestra la tabla de asignación de slots por demanda."""
    from rich.table import Table
    
    # Determinar nodos regionales y vecinos si hay una región activa
    region_nodes = set()
    neighbor_nodes = set()
    if region_name:
        from src.config import NETWORK_JSON
        node_to_region, region_to_nodes = get_region_mappings(NETWORK_JSON)
        if region_name in region_to_nodes:
            region_nodes = set(region_to_nodes[region_name])
            G = topo.get_graph()
            for node in region_nodes:
                if node in G:
                    for neighbor in G.neighbors(node):
                        if neighbor not in region_nodes:
                            neighbor_nodes.add(neighbor)

    title_str = "📋 Detalle de Asignación de Slots por Demanda (Último Episodio de Evaluación)"
    if region_name:
        title_str = f"📋 Detalle de Asignación de Slots por Demanda (Región: {region_name}) (Último Episodio de Evaluación)"

    table = Table(
        title=f"[bold #00d7ff]{title_str}[/bold #00d7ff]",
        title_justify="left",
        show_header=True,
        header_style="bold #0055aa",
        border_style="#0055aa",
    )
    table.add_column("ID", justify="right", style="cyan", no_wrap=True)
    table.add_column("Tipo", justify="center")
    table.add_column("Origen → Destino", style="magenta")
    table.add_column("Bitrate", justify="right", style="green")
    table.add_column("Estado", justify="center")
    table.add_column("Slots", justify="center", style="yellow")
    table.add_column("Ruta", style="blue")
    
    for event in sorted(all_events, key=lambda x: (0 if x.demand_id < 0 else 1, x.demand_id)):
        d = demands_map.get(event.demand_id)
        
        # Si hay región activa, omitir demandas externas a la región y sus vecinos
        if region_name:
            if d:
                in_region = is_demand_in_region(d, region_nodes, neighbor_nodes)
            elif event.path:
                from src.demands import Demand
                dummy_demand = Demand(
                    demand_id=event.demand_id,
                    source=event.path[0],
                    destination=event.path[-1],
                    bitrate=event.bitrate_gbps,
                    precomputed_paths=()
                )
                in_region = is_demand_in_region(dummy_demand, region_nodes, neighbor_nodes)
            else:
                in_region = False
            
            if not in_region:
                continue
                
        if d:
            src_dst = f"{d.source} → {d.destination}"
        elif event.path:
            src_dst = f"{event.path[0]} → {event.path[-1]}"
        else:
            src_dst = "Desconocido"
            
        if event.demand_id < 0:
            tipo_str = "[cyan]Base (Fijo)[/cyan]"
        else:
            tipo_str = "[magenta]PPO (Modelo)[/magenta]"
        
        if event.accepted:
            status = "[bold green]Aceptada[/bold green]"
            slots_str = f"[{event.start_slot}, {event.start_slot + event.num_slots})"
            path_str = " → ".join(event.path)
        else:
            status = "[bold red]Bloqueada[/bold red]"
            slots_str = "-"
            path_str = "-"
            
        table.add_row(
            str(event.demand_id),
            tipo_str,
            src_dst,
            f"{event.bitrate_gbps:.0f}G",
            status,
            slots_str,
            path_str
        )
        
    console.print("\n")
    console.print(table)
    console.print("\n")


# ─────────────────────────────────────────────────────────────────────────────
# Evaluación del modelo PPO
# ─────────────────────────────────────────────────────────────────────────────

def run_ppo_evaluation_with_dist(
    model_path: str,
    demand_manager: Optional[DemandManager] = None,
    region_name: Optional[str] = None,
) -> Tuple[Optional[dict], Optional[dict]]:
    """Evalúa un modelo PPO guardado y retorna métricas y distribución de caminos."""
    console.print(Rule("[bold #00d7ff]⑦ Evaluación del Agente PPO[/bold #00d7ff]"))

    n_episodes_str = questionary.select(
        "¿Cuántos episodios de evaluación?",
        choices=["5", "10", "20", "50"],
        default="10",
        style=Q_STYLE,
    ).ask()

    if n_episodes_str is None:
        return None, None

    n_episodes = int(n_episodes_str)

    try:
        from src.train import load_model
        from src.env import REFEFOEnv
        import numpy as np

        model = load_model(model_path)
        env = REFEFOEnv(demand_manager=demand_manager, shuffle_demands=False, seed=100, region_name=region_name)

        all_metrics = []
        path_counts = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, "blocked": 0}

        with Progress(
            SpinnerColumn(style="#00d7ff"),
            TextColumn("[progress.description]{task.description}"),
            transient=True,
            console=console,
        ) as progress:
            task = progress.add_task("Evaluando modelo...", total=n_episodes)

            for episode in range(n_episodes):
                obs, info = env.reset(seed=100 + episode)
                terminated = False
                episode_reward = 0.0

                while not terminated:
                    action, _ = model.predict(obs, deterministic=True)

                    path_idx = int(action) // 3
                    block_idx = int(action) % 3

                    obs, reward, terminated, truncated, info = env.step(int(action))
                    episode_reward += reward

                    # Rastrear decisiones
                    if env.metrics.events:
                        last_event = env.metrics.events[-1]
                        if last_event.accepted:
                            path_counts[path_idx] += 1
                        else:
                            path_counts["blocked"] += 1

                metrics = env.metrics.get_summary()
                metrics["episode_reward"] = episode_reward
                all_metrics.append(metrics)

                progress.update(task, advance=1, description=f"Evaluando modelo (Episodio {episode+1}/{n_episodes})...")

        # Promediar métricas
        avg_metrics = {}
        for key in all_metrics[0]:
            avg_metrics[f"avg_{key}"] = np.mean([m[key] for m in all_metrics])

        summary = {
            "total_demanded": avg_metrics.get("avg_total_demanded", 0),
            "total_accepted": avg_metrics.get("avg_total_accepted", 0),
            "total_blocked": avg_metrics.get("avg_total_blocked", 0),
            "blocking_probability": avg_metrics.get("avg_blocking_probability", 0),
            "avg_path_length_km": avg_metrics.get("avg_avg_path_length_km", 0),
            "avg_gsnr_db": avg_metrics.get("avg_avg_gsnr_db", 0),
            "avg_osnr_db": avg_metrics.get("avg_avg_osnr_db", 0),
            "avg_hops": avg_metrics.get("avg_avg_hops", 0),
            "total_throughput_gbps": avg_metrics.get("avg_total_throughput_gbps", 0),
            "spectral_utilization": avg_metrics.get("avg_spectral_utilization", 0),
            "spectral_fragmentation": avg_metrics.get("avg_spectral_fragmentation", 0),
        }

        # Guardar eventos de asignación y mapa de demandas para visualización posterior
        all_events = env.metrics.events + getattr(env, "base_events", [])
        demands_map = {d.demand_id: d for d in env.demand_manager.demands}
        summary["all_events"] = all_events
        summary["demands_map"] = demands_map

        env.close()
        return summary, path_counts

    except Exception as exc:
        console.print(f"[red]❌ Error al evaluar: {exc}[/red]")
        return None, None


# ─────────────────────────────────────────────────────────────────────────────
# Tabla comparativa
# ─────────────────────────────────────────────────────────────────────────────

def show_comparison(
    ff_baseline: dict,
    ppo: Optional[dict],
    ppo_path_dist: Optional[dict] = None,
) -> None:
    """
    Muestra una tabla comparativa entre First-Fit y PPO.

    Args:
        ff_baseline: Métricas del baseline First-Fit.
        ppo: Métricas del agente PPO (puede ser None).
        ppo_path_dist: Distribución de K-paths elegidos por PPO.
    """
    if ppo is None:
        return

    has_ppo = ppo is not None
    title_rule = "⑧ Comparación: First-Fit vs PPO"

    console.print(Rule(f"[bold #00d7ff]{title_rule}[/bold #00d7ff]"))

    table = Table(
        title=f"[bold]Resultados Comparativos[/bold]",
        box=box.DOUBLE_EDGE,
        border_style="#0055aa",
        header_style="bold #00d7ff",
        show_header=True,
    )

    table.add_column("Métrica", style="bold", min_width=38)
    table.add_column("First-Fit (Baseline)", justify="center", min_width=20)
    if has_ppo:
        table.add_column("PPO (RL)", justify="center", min_width=20)
    if has_ppo:
        table.add_column("Mejora FF→PPO", justify="center", min_width=13)

    def pct_delta(b: float, p: float, lower_is_better: bool) -> str:
        if b == 0:
            return "[dim]—[/dim]"
        diff = ((p - b) / b) * 100
        if abs(diff) < 0.05:
            return "[dim]0.0%[/dim]"
        if lower_is_better:
            color = "green" if diff < 0 else "red"
            arrow = "▼" if diff < 0 else "▲"
        else:
            color = "green" if diff > 0 else "red"
            arrow = "▲" if diff > 0 else "▼"
        return f"[{color}]{arrow} {abs(diff):.1f}%[/{color}]"

    metrics_conf = [
        ("Blocking Probability (Tasa de Bloqueo)", "blocking_probability",  True,  "{:.2f}%"),
        ("Longitud de Ruta (Promedio)",             "avg_path_length_km",    True,  "{:.1f} km"),
        ("Cantidad de Saltos por Recorrido",         "avg_hops",              True,  "{:.2f}"),
        ("Calidad de Señal (GSNR Promedio)",          "avg_gsnr_db",           False, "{:.2f} dB"),
        ("Calidad de Señal (OSNR Promedio)",          "avg_osnr_db",           False, "{:.2f} dB"),
        ("Throughput Total",                          "total_throughput_gbps", False, "{:.0f} Gbps"),
        ("Utilización Espectral",                     "spectral_utilization",  False, "{:.2f}%"),
        ("Fragmentación Espectral",                   "spectral_fragmentation",True,  "{:.4f}"),
    ]

    for label, key, lower_is_better, fmt in metrics_conf:
        ff_val = ff_baseline.get(key, 0)
        ppo_val = ppo.get(key, 0) if has_ppo else None

        def _fmt(val):
            if val is None:
                return "[dim]—[/dim]"
            if "%" in fmt:
                return fmt.format(val * 100)
            return fmt.format(val)

        row = [label, _fmt(ff_val)]
        if has_ppo:
            row.append(_fmt(ppo_val))
            row.append(pct_delta(ff_val, ppo_val, lower_is_better))

        table.add_row(*row)

    console.print(table)
    if has_ppo:
        console.print(
            "\n  [dim]▼ = reducción (bueno para BP/distancia/fragmentación)\n"
            "  ▲ = aumento (bueno para GSNR/OSNR/throughput)[/dim]\n"
        )

    # ── Distribución de K-Paths elegidos por PPO ──────────────────────────────
    if ppo_path_dist is not None and has_ppo:
        dist_table = Table(
            title="[bold]Distribución de K-Paths Elegidos por PPO[/bold]",
            box=box.ROUNDED,
            border_style="#0055aa",
            header_style="bold #00d7ff",
            show_header=True,
        )
        dist_table.add_column("Camino Candidato", style="bold", min_width=22)
        dist_table.add_column("Cantidad", justify="center", min_width=12)
        dist_table.add_column("% del Total", justify="center", min_width=14)

        total_ppo = sum(v for k, v in ppo_path_dist.items() if isinstance(k, int))
        total_with_blocked = sum(ppo_path_dist.values())

        for k in range(5):
            ppo_val = ppo_path_dist.get(k, 0)
            ppo_pct = (ppo_val / total_with_blocked * 100) if total_with_blocked > 0 else 0
            dist_table.add_row(
                f"Camino {k+1} (k={k+1})",
                str(ppo_val),
                f"{ppo_pct:.1f}%",
            )

        blocked_val = ppo_path_dist.get("blocked", 0)
        blocked_pct = (blocked_val / total_with_blocked * 100) if total_with_blocked > 0 else 0
        dist_table.add_row(
            "[red]Bloqueados[/red]",
            f"[red]{blocked_val}[/red]",
            f"[red]{blocked_pct:.1f}%[/red]",
        )

        console.print("\n")
        console.print(dist_table)
        console.print("\n")


# ─────────────────────────────────────────────────────────────────────────────
# Comparación de recorrido individual  (Punto 1: la tabla ya funciona bien)
# ─────────────────────────────────────────────────────────────────────────────

def get_allocation_from_csv(
    csv_path: Path,
    source: str,
    destination: str,
    topo: TopologyManager,
) -> Tuple[bool, List[str], int, int, str]:
    """
    Busca la asignación de una demanda entre source y destination en el CSV de ocupación.
    Retorna: (success, path, start_slot, num_slots, status_str)
    """
    import pandas as pd
    import re
    import networkx as nx

    if not csv_path.exists():
        return False, [], 0, 0, "[red]Archivo no encontrado[/red]"

    df = pd.read_csv(csv_path)
    slot_cols = [c for c in df.columns if c.startswith('Slot_')]
    G = topo.get_graph()

    # Agrupar enlaces y slots por cada identificador de demanda
    demand_edges = {}
    demand_slots = {}  # key -> set of slot indices (0-based)

    # Compilar regex para los nombres de las columnas de slot (e.g. Slot_15 -> index 14)
    slot_idx_pattern = re.compile(r'Slot_(\d+)')

    for idx, row in df.iterrows():
        u = row['Nodo_Origen'].removeprefix('roadm ').strip()
        v = row['Nodo_Destino'].removeprefix('roadm ').strip()
        u = topo.normalize_node_name(u)
        v = topo.normalize_node_name(v)

        for col in slot_cols:
            val = row[col]
            if pd.notna(val) and str(val).strip():
                val = str(val).strip()
                if val not in demand_edges:
                    demand_edges[val] = []
                    demand_slots[val] = set()
                demand_edges[val].append((u, v))
                
                m = slot_idx_pattern.match(col)
                if m:
                    # Guardamos el índice 0-based
                    demand_slots[val].add(int(m.group(1)) - 1)

    # Buscar el identificador que coincida con origen y destino
    pattern = re.compile(r'roadm\s+(.*?)-roadm\s+(.*?)_(\d+)G_')
    
    source_norm = topo.normalize_node_name(source)
    dest_norm = topo.normalize_node_name(destination)

    matched_key = None
    for demand_str in demand_edges.keys():
        match = pattern.match(demand_str)
        if not match:
            continue
        src, dest, speed = match.groups()
        src = topo.normalize_node_name(src)
        dest = topo.normalize_node_name(dest)
        
        if (src == source_norm and dest == dest_norm) or (src == dest_norm and dest == source_norm):
            matched_key = demand_str
            break

    if not matched_key:
        return False, [], 0, 0, "[red]BLOQUEADO[/red]"

    edges = demand_edges[matched_key]
    slots = sorted(list(demand_slots[matched_key]))

    # Reconstruir camino
    subG = nx.Graph()
    subG.add_edges_from(edges)
    path = None
    if source_norm in subG and dest_norm in subG:
        try:
            path = nx.shortest_path(subG, source=source_norm, target=dest_norm)
        except nx.NetworkXNoPath:
            pass

    if path is None:
        try:
            path = nx.shortest_path(G, source=source_norm, target=dest_norm, weight='length_km')
        except (nx.NetworkXNoPath, KeyError):
            pass

    if not path:
        return False, [], 0, 0, "[red]Camino no reconstruible[/red]"

    start_slot = slots[0] if slots else 0
    num_slots = len(slots)

    return True, path, start_slot, num_slots, "[green]Asignado con éxito[/green]"


def compare_individual_route(
    topo: TopologyManager,
    spectrum: SpectrumManager,
    gnpy: GNPyInterface,
    source: str,
    destination: str,
    dm: DemandManager,
    model_path: Optional[str] = None,
    baseline_type: str = "FirstFit"
) -> None:
    """Compara en detalle el ruteo individual de First-Fit o Pulp contra PPO."""

    # Buscar automáticamente el bitrate en las demandas cargadas para este par origen-destino
    matching_demands = [
        d for d in dm.demands 
        if (d.source == source and d.destination == destination) or 
           (d.source == destination and d.destination == source)
    ]
    if matching_demands:
        bitrate = matching_demands[0].bitrate
        bitrate_str = f"{int(bitrate)} Gbps"
    else:
        # Fallback razonable por si es un par personalizado no registrado
        bitrate = 100.0
        bitrate_str = "100 Gbps"

    # Cargar modelo PPO si no está especificado
    if not model_path:
        from src.config import MODELS_DIR
        models = sorted(MODELS_DIR.glob("*.zip"))
        # Excluir el temporal si existe
        models = [m for m in models if not m.stem.startswith("_ppo_temp")]
        if models:
            choices_m = [str(p) for p in models] + ["Especificar ruta..."]
            sel = questionary.select("¿Qué modelo usar?", choices=choices_m, style=Q_STYLE).ask()
            if sel == "Especificar ruta...":
                model_path = Prompt.ask("Ruta del modelo", console=console)
            else:
                model_path = sel
        else:
            console.print("[yellow]⚠️  No se encontró ningún modelo PPO entrenado en results/models/.[/yellow]")
            console.print("[yellow]Por favor, entrená o cargá un modelo antes de comparar recorrido.[/yellow]")
            return

    with console.status("Cargando modelo PPO y evaluando recorrido..."):
        from src.train import load_model
        from src.env import REFEFOEnv
        from src.demands import Demand
        from src.config import ROUTING, ENV

        model = load_model(model_path)

        mock_demand = Demand(
            demand_id=9999,
            source=source,
            destination=destination,
            bitrate=bitrate,
            precomputed_paths=()
        )

        env = REFEFOEnv(shuffle_demands=False)
        env.spectrum = spectrum
        env.rsa.spectrum = spectrum

        paths, candidates = env.rsa.get_candidates(
            demand=mock_demand,
            k=5,
            candidates_per_path=3
        )

        obs = env._build_observation(mock_demand, paths, candidates)

        action, _ = model.predict(obs, deterministic=True)
        path_idx = int(action) // 3
        block_idx = int(action) % 3

    # Construir información del Baseline (desde CSV correspondiente)
    if baseline_type == "Pulp":
        csv_path = PROJECT_ROOT / "data" / "ocupacion_refefo_pulp_V2.csv"
        label_baseline = "Pulp (Baseline)"
    else:
        csv_path = PROJECT_ROOT / "data" / "ocupacion_refefo_firstfit_V2.csv"
        label_baseline = "First-Fit (Baseline)"

    base_ok, base_path, base_start, base_num_slots, base_status = get_allocation_from_csv(
        csv_path, source, destination, topo
    )

    if base_ok:
        base_len = sum(topo.get_edge_length(u, v) for u, v in zip(base_path[:-1], base_path[1:])) if base_path else 0.0
        base_slots = f"Slots [{base_start}, {base_start + base_num_slots - 1}]  ({base_num_slots} slots)"
    else:
        # Fallback a Dijkstra en topología limpia si no se encuentra en el CSV
        fallback_paths = topo.get_k_shortest_paths(source, destination, k=1)
        base_path = fallback_paths[0][0] if fallback_paths else []
        base_len = fallback_paths[0][1] if fallback_paths else 0.0
        base_slots = "[red]Sin slots contiguos libres / Bloqueado en CSV[/red]"
        base_status = "[red]BLOQUEADO[/red]"

    # Construir información de PPO
    ppo_ok = path_idx < len(candidates) and block_idx < len(candidates[path_idx])
    if ppo_ok:
        ppo_cand = candidates[path_idx][block_idx]
        ppo_path = ppo_cand.path
        ppo_len = ppo_cand.path_length_km
        ppo_slots = f"Slots [{ppo_cand.start_slot}, {ppo_cand.start_slot + ppo_cand.num_slots - 1}]  ({ppo_cand.num_slots} slots)"
        ppo_status = "[green]Asignado con éxito[/green]"
    else:
        ppo_path = paths[path_idx] if path_idx < len(paths) else []
        ppo_len = sum(topo.get_edge_length(u, v) for u, v in zip(ppo_path[:-1], ppo_path[1:])) if ppo_path else 0.0
        ppo_slots = "[red]Acción inválida / Sin slots contiguos libres[/red]"
        ppo_status = "[red]BLOQUEADO[/red]"

    # Renderizar comparación
    from src.config import FLEX_GRID as FG
    num_slots_needed = FG.slots_by_bitrate.get(int(bitrate), 4)

    table = Table(
        title=f"[bold]Comparación de Recorrido: {source} ➔ {destination}  |  {bitrate_str}  |  {num_slots_needed} slots requeridos[/bold]",
        box=box.ROUNDED,
        border_style="#0055aa",
        show_header=True,
        header_style="bold #00d7ff",
    )
    table.add_column("Propiedad", style="bold", min_width=24)
    table.add_column(label_baseline, justify="left", min_width=34)
    table.add_column("PPO (RL Agent)", justify="left", min_width=34)

    def route_to_str(path):
        if not path:
            return "N/A"
        if len(path) <= 6:
            return " ➔ ".join(path)
        return f"{' ➔ '.join(path[:3])} ➔ ... ➔ {' ➔ '.join(path[-2:])}"

    base_occ  = env.spectrum.get_path_occupancy(base_path) if base_path else 0.0
    ppo_occ = env.spectrum.get_path_occupancy(ppo_path) if ppo_path else 0.0
    base_frag  = env.spectrum.get_path_fragmentation(base_path) if base_path else 0.0
    ppo_frag = env.spectrum.get_path_fragmentation(ppo_path) if ppo_path else 0.0

    table.add_row("Estado de Asignación",           base_status,  ppo_status)
    table.add_row("Ruta Elegida",
                  f"Camino en CSV" if base_ok else "Camino Fallback (Fallo)",
                  f"Camino {path_idx+1} (k={path_idx+1})" if ppo_ok else f"Camino {path_idx+1} (Fallo)")
    table.add_row("Longitud de Ruta",               f"{base_len:.1f} km",        f"{ppo_len:.1f} km")
    table.add_row("Cantidad de Saltos",             f"{len(base_path)-1}" if base_path else "0",
                                                    f"{len(ppo_path)-1}" if ppo_path else "0")
    table.add_row("Utilización Espectral del Camino", f"{base_occ*100:.2f}%",   f"{ppo_occ*100:.2f}%")
    table.add_row("Fragmentación del Camino",          f"{base_frag:.4f}",       f"{ppo_frag:.4f}")
    table.add_row("Asignación de Espectro",            base_slots,               ppo_slots)
    table.add_row("Recorrido de Nodos",                route_to_str(base_path),  route_to_str(ppo_path))

    console.print("\n")
    console.print(table)
    console.print("\n")


# ─────────────────────────────────────────────────────────────────────────────
# Menú principal de acciones
# ─────────────────────────────────────────────────────────────────────────────

def main_menu_after_paths(
    topo: TopologyManager,
    spectrum: SpectrumManager,
    rsa: RSAManager,
    gnpy: GNPyInterface,
    dm: DemandManager,
    chosen_paths: List[List[str]],
    ff_baseline_results: dict,
    pulp_baseline_results: dict,
    source: str,
    destination: str,
) -> None:
    """Menú de acciones después de elegir los paths."""

    ppo_results = None
    ppo_path_dist = None
    model_path = None

    while True:
        console.print(Rule("[bold #00d7ff]¿Qué querés hacer?[/bold #00d7ff]"))

        action = questionary.select(
            "Acción:",
            choices=[
                "📊  Ver métricas del Baseline First-Fit",
                "📊  Ver métricas del Baseline Pulp",
                "⚖️   Configurar pesos de recompensa y entrenar PPO",
                "📈  Evaluar modelo PPO guardado",
                "📋  Ver Detalle de Asignación de Slots (Último Episodio PPO)",
                "📋  Comparar First-Fit vs PPO",
                "📋  Comparar Pulp vs PPO",
                "🔙  Volver a elegir otro par origen-destino",
                "❌  Salir",
            ],
            style=Q_STYLE,
        ).ask()

        if action is None or "Salir" in action:
            sys.exit(0)

        elif "First-Fit" in action and "Comparar" not in action and "vs" not in action:
            show_results(ff_baseline_results, "Baseline First-Fit")

        elif "Pulp" in action and "Comparar" not in action and "vs" not in action:
            show_results(pulp_baseline_results, "Baseline Pulp")

        elif "Comparar First-Fit vs PPO" in action:
            compare_individual_route(topo, spectrum, gnpy, source, destination, dm, model_path, "FirstFit")

        elif "Comparar Pulp vs PPO" in action:
            compare_individual_route(topo, spectrum, gnpy, source, destination, dm, model_path, "Pulp")

        elif "pesos" in action or "entrenar" in action.lower():
            weights = configure_reward_weights()
            model_path = run_ppo_training(weights)
            if model_path:
                ppo_results_raw, ppo_dist_raw = run_ppo_evaluation_with_dist(model_path)
                if ppo_results_raw:
                    ppo_results = ppo_results_raw
                    ppo_path_dist = ppo_dist_raw
                    show_results(ppo_results, "Agente PPO")

        elif "Evaluar" in action:
            from src.config import MODELS_DIR
            saved_models = [m for m in sorted(MODELS_DIR.glob("*.zip"))
                            if not m.stem.startswith("_ppo_temp")]

            if not saved_models:
                console.print("[yellow]No hay modelos guardados en results/models/[/yellow]")
                custom = questionary.confirm("¿Especificar ruta manualmente?", style=Q_STYLE).ask()
                if custom:
                    model_path = Prompt.ask("Ruta del modelo (.zip)", console=console)
                else:
                    continue
            else:
                choices = [str(p) for p in saved_models] + ["Especificar ruta..."]
                sel = questionary.select("¿Qué modelo evaluar?", choices=choices, style=Q_STYLE).ask()
                if sel == "Especificar ruta...":
                    model_path = Prompt.ask("Ruta del modelo", console=console)
                else:
                    model_path = sel

            if model_path:
                ppo_results_raw, ppo_dist_raw = run_ppo_evaluation_with_dist(model_path)
                if ppo_results_raw:
                    ppo_results = ppo_results_raw
                    ppo_path_dist = ppo_dist_raw
                    show_results(ppo_results, "Agente PPO (evaluación)")

        elif "Ver Detalle de Asignación de Slots" in action:
            if ppo_results is None or "all_events" not in ppo_results:
                console.print("[yellow]Primero debés evaluar o entrenar el modelo PPO para cargar los datos.[/yellow]\n")
            else:
                print_slot_allocation_table(
                    ppo_results["all_events"],
                    ppo_results["demands_map"],
                    None,
                    topo,
                )

        elif "Volver" in action:
            return


# ─────────────────────────────────────────────────────────────────────────────
# Punto de entrada
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    os.environ["PYTHONWARNINGS"] = "ignore"

    show_banner()

    # Cargar componentes
    topo, spectrum, rsa, gnpy, dm = load_components()

    console.print(f"\n  [green]✓ Sistema listo:[/green] "
                  f"[bold]{topo.number_of_nodes()}[/bold] nodos · "
                  f"[bold]{topo.number_of_edges()}[/bold] enlaces · "
                  f"[bold]{len(dm)}[/bold] demandas · "
                  f"[bold]{gnpy.cache_size()}[/bold] entradas GNPy\n")

    # Popular espectro con la ocupación FirstFit desde el CSV
    console.print("[dim]Cargando baseline FirstFit para popular el espectro...[/dim]")
    ff_baseline_results = load_firstfit_baseline_metrics(topo, gnpy, spectrum)

    if ff_baseline_results:
        console.print(
            f"  [green]✓ FirstFit:[/green] "
            f"BP={ff_baseline_results.get('blocking_probability', 0)*100:.2f}% · "
            f"Throughput={ff_baseline_results.get('total_throughput_gbps', 0):.0f} Gbps"
        )

    # Cargar baseline Pulp para métricas sin popular espectro (para no sobreescribir FirstFit)
    console.print("[dim]Cargando baseline Pulp...[/dim]")
    pulp_baseline_results = load_pulp_baseline_metrics(topo, gnpy, None)

    if pulp_baseline_results:
        console.print(
            f"  [green]✓ Pulp:[/green] "
            f"BP={pulp_baseline_results.get('blocking_probability', 0)*100:.2f}% · "
            f"Throughput={pulp_baseline_results.get('total_throughput_gbps', 0):.0f} Gbps\n"
        )

    while True:
        # ① Elegir par origen-destino (o modo región)
        selection = select_nodes(topo)
        if selection[0] == "REGION_MODE":
            region_name = selection[1]
            run_region_menu(region_name, topo, gnpy, dm)
            continue

        source, destination = selection

        # ② Ver y elegir paths
        chosen_paths, max_hops = show_and_select_paths(topo, gnpy, source, destination)

        # ③ Menú de acciones
        main_menu_after_paths(
            topo, spectrum, rsa, gnpy, dm,
            chosen_paths,
            ff_baseline_results,
            pulp_baseline_results,
            source,
            destination,
        )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        console.print("\n\n[bold #00d7ff]Interrumpido por el usuario.[/bold #00d7ff]\n")
        sys.exit(0)
