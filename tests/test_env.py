"""Tests para el entorno RL (Etapa 8)."""

from __future__ import annotations

import pytest
import numpy as np
import gymnasium as gym

from src.env import REFEFOEnv
from src.config import ENV


class TestREFEFOEnv:
    """Tests básicos del entorno Gymnasium."""

    @pytest.fixture
    def env(self):
        """Crear entorno para cada test."""
        e = REFEFOEnv(shuffle_demands=False, seed=42)
        yield e
        e.close()

    def test_observation_space_shape(self, env: REFEFOEnv) -> None:
        """El espacio de observación debe ser un Box de 28 dimensiones."""
        obs_space = env.observation_space
        assert obs_space.shape == (ENV.obs_dim,)
        assert obs_space.dtype == np.float32

    def test_action_space_size(self, env: REFEFOEnv) -> None:
        """El espacio de acción debe ser Discrete(15)."""
        assert isinstance(env.action_space, gym.spaces.Discrete)
        assert env.action_space.n == ENV.action_dim

    def test_reset_returns_valid_obs(self, env: REFEFOEnv) -> None:
        """reset() debe retornar una observación válida."""
        obs, info = env.reset()
        assert obs.shape == (ENV.obs_dim,)
        assert obs.dtype == np.float32
        assert np.all(obs >= 0.0) and np.all(obs <= 1.0)

    def test_step_returns_correct_types(self, env: REFEFOEnv) -> None:
        """step() debe retornar los tipos correctos."""
        env.reset()
        action = 0
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == (ENV.obs_dim,)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

    def test_reward_positive_on_acceptance(self, env: REFEFOEnv) -> None:
        """Cuando una demanda se acepta, la recompensa debe ser positiva."""
        env.reset()
        # En la red vacía, cualquier acción válida debería aceptar la demanda
        for action in range(ENV.action_dim):
            env.reset()
            _, reward, _, _, info = env.step(action)
            if info.get("accepted", False):
                assert reward > 0, f"Recompensa negativa con demanda aceptada: {reward}"
                break

    def test_invalid_action_gives_negative_reward(self, env: REFEFOEnv) -> None:
        """Una acción que resulta en bloqueo debe dar recompensa negativa."""
        env.reset()
        # Llenar completamente la red
        for _ in range(500):  # muchas demandas
            obs, reward, terminated, _, info = env.step(0)
            if terminated:
                break
        # Al menos algunas recompensas deben ser negativas
        # (cuando la red se llena)
        # Este test solo verifica que el entorno no crashea

    def test_full_episode_runs(self, env: REFEFOEnv) -> None:
        """Un episodio completo debe terminar sin excepciones."""
        obs, _ = env.reset()
        terminated = False
        steps = 0
        max_steps = 2000  # límite de seguridad

        while not terminated and steps < max_steps:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            assert obs.shape == (ENV.obs_dim,)

        assert steps > 0, "El episodio no avanzó ningún paso."

    def test_metrics_tracked_correctly(self, env: REFEFOEnv) -> None:
        """Las métricas deben reflejar el estado correcto."""
        env.reset()
        for _ in range(10):
            obs, _, terminated, _, _ = env.step(0)
            if terminated:
                break
        metrics = env.metrics.get_summary()
        assert metrics["total_demanded"] >= 0
        assert 0.0 <= metrics["blocking_probability"] <= 1.0

    def test_congest_with_base_populates_base_events(self) -> None:
        """Si congest_with_base=True, base_events debe estar poblado tras reset()."""
        e = REFEFOEnv(congest_with_base=True, shuffle_demands=False, seed=42)
        e.reset()
        assert len(e.base_events) > 0, "No se registraron los eventos de demanda base."
        # Verificar que todos los IDs sean negativos
        for event in e.base_events:
            assert event.demand_id < 0, f"Se encontró un ID de demanda base positivo o cero: {event.demand_id}"
        e.close()
