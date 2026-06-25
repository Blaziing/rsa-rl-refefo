"""
config.py — Configuración centralizada del proyecto RSA-RL REFEFO.

Todos los hiperparámetros, rutas de archivos y constantes del sistema
se definen aquí para facilitar su modificación sin tocar el código de los módulos.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

# ── Rutas base ────────────────────────────────────────────────────────────────
# Raíz del proyecto: directorio padre de src/
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
MODELS_DIR: Path = RESULTS_DIR / "models"
LOGS_DIR: Path = RESULTS_DIR / "logs"

# ── Archivos de datos ─────────────────────────────────────────────────────────
NETWORK_JSON: Path = DATA_DIR / "network_mashe.json"
EQUIPMENT_JSON: Path = DATA_DIR / "equipament_real_marcos_corregido.json"
DEMANDA_BASE_CSV: Path = DATA_DIR / "Demanda_Base.csv"
DEMANDAS_REFEFO_CSV: Path = DATA_DIR / "Demandas_REFEFO.csv"


# ── Modelo espectral Flex-Grid ────────────────────────────────────────────────
@dataclass(frozen=True)
class FlexGridConfig:
    """Parámetros del modelo espectral Flex-Grid.

    Según ITU-T G.694.1, la granularidad mínima es 6.25 GHz.
    Usamos slots de 12.5 GHz (el estándar más común en sistemas actuales).
    Con f_min=191.3 THz y f_max=196.1 THz → 4800 GHz de banda total.
    En 12.5 GHz/slot → 384 slots máximos posibles.
    El equipo del proyecto usa 304 slots efectivos.
    """

    num_slots: int = 304                 # slots por enlace
    slot_width_ghz: float = 12.5        # ancho de cada slot en GHz
    f_min_thz: float = 191.3            # frecuencia mínima en THz
    f_max_thz: float = 196.1            # frecuencia máxima en THz

    # Slots necesarios por bitrate (calculados desde baud_rate y modulación)
    # 100G DP-QPSK @ 31.6 GBaud → 50 GHz → 4 slots de 12.5 GHz
    # 200G DP-16QAM @ 31.6 GBaud → 50 GHz → 4 slots
    # 300G DP-8QAM @ 63.1 GBaud → 100 GHz → 8 slots
    # 400G DP-16QAM @ 63.1 GBaud → 100 GHz → 8 slots
    slots_by_bitrate: Dict[int, int] = field(default_factory=lambda: {
        100: 4,
        200: 4,
        300: 8,
        400: 8,
    })


FLEX_GRID = FlexGridConfig()


# ── Routing ───────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class RoutingConfig:
    """Parámetros para el cálculo de rutas."""

    k_paths: int = 5                    # número de caminos más cortos a computar
    weight_attribute: str = "length_km" # atributo de peso en el grafo NetworkX
    max_path_length_km: float = 6000.0  # longitud máxima esperada para normalización


ROUTING = RoutingConfig()


# ── Entorno RL ────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class EnvConfig:
    """Parámetros del entorno Gymnasium REFEFOEnv."""

    # Observación
    obs_dim: int = 33               # 3 (demanda) + 5 paths × 6 features
    path_features: int = 6          # por cada path: length, occupancy, frag, gsnr, osnr, is_available
    num_candidate_paths: int = 5    # K paths candidatos

    # Acciones
    candidates_per_path: int = 3    # bloques candidatos por path
    # acción total = num_candidate_paths × candidates_per_path = 15
    action_dim: int = 15

    # Normalización de GSNR/OSNR
    gsnr_max_db: float = 30.0
    gsnr_min_db: float = 0.0
    osnr_max_db: float = 40.0
    osnr_min_db: float = 0.0

    # Valores de GSNR/OSNR para path inactivo (padding)
    pad_gsnr: float = 0.0
    pad_osnr: float = 0.0

    # Semilla aleatoria
    seed: int = 42


ENV = EnvConfig()


# ── Función de recompensa ─────────────────────────────────────────────────────
@dataclass
class RewardWeights:
    """Pesos de la función de recompensa multiobjetivo.

    La recompensa final es:
        reward = w_acceptance × r_acc
               + w_gsnr       × r_gsnr
               + w_osnr       × r_osnr
               + w_distance   × r_dist
               + w_occupancy  × r_occ
               - w_fragment   × r_frag

    Todos los componentes r_* están normalizados en [-1, 1] o [0, 1].
    El componente de aceptación domina (+100 / -100) para guiar aprendizaje.
    Los demás ajustan la calidad de la solución aceptada.
    """

    # Aceptación: +100 si la demanda se asigna, -100 si se bloquea
    w_acceptance: float = 150.0

    # Calidad óptica (premiar GSNR y OSNR altos)
    w_gsnr: float = 4.0
    w_osnr: float = 1.5

    # Eficiencia de ruta (penalizar rutas largas)
    w_distance: float = 2.0

    # Eficiencia espectral (premiar caminos menos congestionados)
    w_occupancy: float = 3.0

    # Fragmentación (penalizar aumento de fragmentación)
    w_fragment: float = 1.0


REWARD = RewardWeights()


# ── GNPy ─────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class GNPyConfig:
    """Configuración de la interfaz con GNPy."""

    # Si True, se usan los valores pre-calculados del CSV (modo rápido)
    use_precomputed: bool = True

    # Valor de GSNR fallback cuando GNPy no puede calcular (path muy largo, etc.)
    fallback_gsnr_db: float = 0.0
    fallback_osnr_db: float = 0.0

    # Umbral mínimo de GSNR para considerar un path viable (sin regeneración)
    gsnr_threshold_db: float = 12.5  # dB, típico para 100G DP-QPSK


GNPY = GNPyConfig()


# ── PPO (Stable-Baselines3) ───────────────────────────────────────────────────
@dataclass(frozen=True)
class PPOConfig:
    """Hiperparámetros para el entrenamiento PPO."""

    total_timesteps: int = 500_000
    learning_rate: float = 3e-4
    n_steps: int = 2048             # pasos por rollout
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99             # factor de descuento
    gae_lambda: float = 0.95        # lambda para GAE
    clip_range: float = 0.2
    ent_coef: float = 0.02          # entropía (exploración)
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    policy: str = "MlpPolicy"

    # Evaluación
    eval_freq: int = 10_000         # cada cuántos pasos evaluar
    n_eval_episodes: int = 3        # episodios para evaluación
    use_tensorboard: bool = True    # cambiar a False para ahorrar espacio en disco (deshabilita logs de Tensorboard)


PPO_CFG = PPOConfig()


# ── Logging ───────────────────────────────────────────────────────────────────
LOGGING_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "standard": {
            "format": "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            "datefmt": "%Y-%m-%d %H:%M:%S",
        },
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "standard",
            "stream": "ext://sys.stdout",
        },
    },
    "root": {
        "handlers": ["console"],
        "level": "INFO",
    },
    "loggers": {
        "src.topology": {"level": "WARNING"},
        "src.spectrum": {"level": "WARNING"},
        "src.rsa":      {"level": "WARNING"},
        "src.env":      {"level": "WARNING"},
        "src.gnpy":     {"level": "WARNING"},  # GNPy es muy verboso
    },
}
