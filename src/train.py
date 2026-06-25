"""
train.py — Entrenamiento, evaluación y gestión del agente PPO para RSA-RL REFEFO.

NOTA: Este módulo es la Etapa 9. Solo debe ejecutarse después de verificar
que todas las etapas anteriores funcionan correctamente.

Funcionalidades:
  - Entrenamiento del agente PPO con Stable-Baselines3.
  - Guardado y carga del modelo entrenado.
  - Evaluación sobre un conjunto de demandas de validación.
  - Logging con TensorBoard.
  - Comparación con baseline First-Fit.

Uso:
    # Entrenamiento
    python src/train.py --train --timesteps 500000

    # Evaluación de un modelo guardado
    python src/train.py --eval --model-path results/models/ppo_refefo

    # Baseline First-Fit
    python src/train.py --baseline
"""

from __future__ import annotations

import argparse
import logging
import logging.config
from pathlib import Path
from typing import Optional

import numpy as np

from src.config import (
    DEMANDAS_REFEFO_CSV,
    LOGGING_CONFIG,
    MODELS_DIR,
    LOGS_DIR,
    PPO_CFG,
    ROUTING,
)
from src.demands import DemandManager
from src.env import REFEFOEnv
from src.metrics import MetricsCollector
from src.rsa import CandidateBlock

logging.config.dictConfig(LOGGING_CONFIG)
logger = logging.getLogger("src.train")

# Crear directorios de resultados si no existen
MODELS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)


# ──────────────────────────────────────────────────────────────────────────────
# Funciones principales
# ──────────────────────────────────────────────────────────────────────────────

def train_ppo(
    total_timesteps: int = PPO_CFG.total_timesteps,
    save_path: Path | str = MODELS_DIR / "ppo_refefo",
    log_path: Path | str = LOGS_DIR,
    seed: int = 42,
    demand_manager: Optional[DemandManager] = None,
    region_name: Optional[str] = None,
) -> None:
    """Entrena el agente PPO sobre el entorno REFEFOEnv.

    Args:
        total_timesteps: Número total de pasos de entrenamiento.
        save_path: Ruta donde guardar el modelo entrenado.
        log_path: Directorio para logs de TensorBoard.
        seed: Semilla para reproducibilidad.
        region_name: Opcional, nombre de la región a restringir en asignación.
    """
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import (
            EvalCallback,
            CheckpointCallback,
            StopTrainingOnRewardThreshold,
        )
        from stable_baselines3.common.env_checker import check_env
        from stable_baselines3.common.monitor import Monitor
    except ImportError:
        logger.error(
            "Stable-Baselines3 no está instalado. "
            "Instalar con: pip install stable-baselines3"
        )
        raise

    logger.info("═══ Iniciando entrenamiento PPO ═══")
    logger.info("Timesteps: %d", total_timesteps)
    logger.info("Guardado en: %s", save_path)

    # ── Crear entorno de entrenamiento ─────────────────────────────────────
    train_env = REFEFOEnv(demand_manager=demand_manager, shuffle_demands=True, seed=seed, region_name=region_name)
    train_env = Monitor(train_env, str(log_path / "train"))

    # ── Verificar compatibilidad del entorno ───────────────────────────────
    logger.info("Verificando compatibilidad del entorno...")
    check_env(train_env, warn=True)

    # ── Crear entorno de evaluación ────────────────────────────────────────
    eval_env = REFEFOEnv(demand_manager=demand_manager, shuffle_demands=False, seed=seed + 1, region_name=region_name)
    eval_env = Monitor(eval_env, str(log_path / "eval"))

    # ── Configurar callbacks ───────────────────────────────────────────────
    save_dir = Path(save_path).parent
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(save_dir / "best"),
        log_path=str(log_path),
        eval_freq=PPO_CFG.eval_freq,
        n_eval_episodes=PPO_CFG.n_eval_episodes,
        deterministic=True,
        verbose=1,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=50_000,
        save_path=str(save_dir / "checkpoints"),
        name_prefix="ppo_refefo",
        verbose=1,
    )

    # ── Crear modelo PPO ───────────────────────────────────────────────────
    model = PPO(
        policy=PPO_CFG.policy,
        env=train_env,
        learning_rate=PPO_CFG.learning_rate,
        n_steps=PPO_CFG.n_steps,
        batch_size=PPO_CFG.batch_size,
        n_epochs=PPO_CFG.n_epochs,
        gamma=PPO_CFG.gamma,
        gae_lambda=PPO_CFG.gae_lambda,
        clip_range=PPO_CFG.clip_range,
        ent_coef=PPO_CFG.ent_coef,
        vf_coef=PPO_CFG.vf_coef,
        max_grad_norm=PPO_CFG.max_grad_norm,
        verbose=0,
        tensorboard_log=str(log_path) if PPO_CFG.use_tensorboard else None,
        device="cpu",
        seed=seed,
    )

    logger.info("Arquitectura PPO:")
    logger.info("  Policy: %s", PPO_CFG.policy)
    logger.info("  learning_rate: %s", PPO_CFG.learning_rate)
    logger.info("  n_steps: %d", PPO_CFG.n_steps)
    logger.info("  batch_size: %d", PPO_CFG.batch_size)

    # ── Entrenamiento ──────────────────────────────────────────────────────
    model.learn(
        total_timesteps=total_timesteps,
        callback=[eval_callback, checkpoint_callback],
        progress_bar=True,
    )

    # ── Guardar modelo final ───────────────────────────────────────────────
    model.save(str(save_path))
    logger.info("Modelo guardado en: %s", save_path)

    train_env.close()
    eval_env.close()


def load_model(model_path: Path | str):
    """Carga un modelo PPO previamente entrenado.

    Args:
        model_path: Ruta al archivo del modelo (con o sin extensión .zip).

    Returns:
        Modelo PPO cargado listo para usar.
    """
    try:
        from stable_baselines3 import PPO
    except ImportError:
        raise ImportError("Stable-Baselines3 no está instalado.")

    model = PPO.load(str(model_path), device="cpu")
    logger.info("Modelo cargado desde: %s", model_path)
    return model


def evaluate_model(
    model_path: Path | str,
    n_episodes: int = PPO_CFG.n_eval_episodes,
    seed: int = 100,
    demand_manager: Optional[DemandManager] = None,
    region_name: Optional[str] = None,
) -> dict:
    """Evalúa un modelo PPO cargado sobre el entorno.

    Args:
        model_path: Ruta al modelo guardado.
        n_episodes: Número de episodios de evaluación.
        seed: Semilla para el entorno de evaluación.
        region_name: Opcional, nombre de la región a restringir en asignación.
    """
    model = load_model(model_path)
    env = REFEFOEnv(demand_manager=demand_manager, shuffle_demands=False, seed=seed, region_name=region_name)

    all_metrics = []
    for episode in range(n_episodes):
        obs, info = env.reset(seed=seed + episode)
        terminated = False
        episode_reward = 0.0

        while not terminated:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            episode_reward += reward

        metrics = env.metrics.get_summary()
        metrics["episode_reward"] = episode_reward
        all_metrics.append(metrics)

        logger.info(
            "Episodio %d: BP=%.4f, Reward=%.2f",
            episode + 1,
            metrics["blocking_probability"],
            episode_reward,
        )

    # Promediar métricas
    avg_metrics = {}
    for key in all_metrics[0]:
        avg_metrics[f"avg_{key}"] = np.mean([m[key] for m in all_metrics])

    logger.info("═══ Evaluación finalizada ═══")
    logger.info("  BP promedio: %.4f", avg_metrics["avg_blocking_probability"])
    logger.info("  GSNR promedio: %.2f dB", avg_metrics["avg_avg_gsnr_db"])
    logger.info("  Reward promedio: %.2f", avg_metrics["avg_episode_reward"])

    env.close()
    return avg_metrics


def run_baseline_first_fit(
    n_demands: Optional[int] = None,
    seed: int = 42,
) -> dict:
    """Ejecuta el baseline First-Fit como referencia para comparación.

    El baseline selecciona siempre el primer path disponible (k=1)
    y el primer bloque espectral libre (First-Fit).

    Args:
        n_demands: Número de demandas a procesar. None = todas.
        seed: Semilla para reproducibilidad.

    Returns:
        Diccionario con métricas del baseline.
    """
    logger.info("═══ Ejecutando baseline First-Fit ═══")
    env = REFEFOEnv(shuffle_demands=False, seed=seed)
    obs, info = env.reset(seed=seed)
    terminated = False
    total_reward = 0.0
    demands_processed = 0

    while not terminated:
        # Política First-Fit: elegir path 0, bloque 0
        action = 0  # path_idx=0, block_idx=0
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        demands_processed += 1

        if n_demands is not None and demands_processed >= n_demands:
            break

    metrics = env.metrics.get_summary()
    metrics["total_reward"] = total_reward

    logger.info("Baseline First-Fit:")
    logger.info("  Demandas procesadas: %d", int(metrics["total_demanded"]))
    logger.info("  Blocking Probability: %.4f", metrics["blocking_probability"])
    logger.info("  Longitud media ruta: %.1f km", metrics["avg_path_length_km"])
    logger.info("  GSNR medio: %.2f dB", metrics["avg_gsnr_db"])

    env.close()
    return metrics


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """Punto de entrada principal del script de entrenamiento."""
    parser = argparse.ArgumentParser(
        description="RSA-RL REFEFO — Entrenamiento y evaluación PPO"
    )
    parser.add_argument(
        "--train", action="store_true", help="Entrenar el agente PPO"
    )
    parser.add_argument(
        "--eval", action="store_true", help="Evaluar un modelo guardado"
    )
    parser.add_argument(
        "--baseline", action="store_true", help="Ejecutar baseline First-Fit"
    )
    parser.add_argument(
        "--timesteps", type=int, default=PPO_CFG.total_timesteps,
        help=f"Pasos de entrenamiento (default: {PPO_CFG.total_timesteps})"
    )
    parser.add_argument(
        "--model-path", type=str, default=str(MODELS_DIR / "ppo_refefo"),
        help="Ruta del modelo (para --eval)"
    )
    parser.add_argument(
        "--episodes", type=int, default=PPO_CFG.n_eval_episodes,
        help=f"Episodios de evaluación (default: {PPO_CFG.n_eval_episodes})"
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Semilla aleatoria"
    )

    args = parser.parse_args()

    if args.train:
        train_ppo(
            total_timesteps=args.timesteps,
            save_path=MODELS_DIR / "ppo_refefo",
            seed=args.seed,
        )

    if args.eval:
        evaluate_model(
            model_path=args.model_path,
            n_episodes=args.episodes,
            seed=args.seed + 100,
        )

    if args.baseline:
        run_baseline_first_fit(seed=args.seed)

    if not any([args.train, args.eval, args.baseline]):
        parser.print_help()


if __name__ == "__main__":
    main()
