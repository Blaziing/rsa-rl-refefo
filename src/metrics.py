"""
metrics.py — Métricas de evaluación para la simulación RSA-RL REFEFO.

Este módulo recopila y calcula todas las métricas de desempeño del sistema,
permitiendo su cálculo en cualquier instante durante la simulación.

Métricas implementadas:
  - Blocking Probability (BP): fracción de demandas bloqueadas.
  - Spectral Utilization: fracción global de slots ocupados.
  - Spectral Fragmentation: índice de fragmentación promedio de la red.
  - Average Path Length: longitud media de las rutas aceptadas.
  - Average GSNR: GSNR medio de las rutas aceptadas.
  - Average OSNR: OSNR medio de las rutas aceptadas.

Decisiones de diseño:
- MetricsCollector usa una lista de eventos para poder recalcular en cualquier
  momento sin necesidad de mantener sumas rodantes.
- Para eficiencia, también mantiene contadores internos que se actualizan
  incrementalmente (O(1) por evento vs O(N) para recalcular todo).
"""

from __future__ import annotations

import logging
import logging.config
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from src.config import LOGGING_CONFIG
from src.spectrum import SpectrumManager

logging.config.dictConfig(LOGGING_CONFIG)
logger = logging.getLogger("src.metrics")


# ──────────────────────────────────────────────────────────────────────────────
# Registro de eventos
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class AssignmentEvent:
    """Registro de un intento de asignación de demanda.

    Atributos:
        demand_id: ID de la demanda.
        accepted: True si fue asignada, False si bloqueada.
        path_length_km: Longitud del path asignado (0.0 si bloqueada).
        gsnr_db: GSNR del path asignado (0.0 si bloqueada).
        osnr_db: OSNR del path asignado (0.0 si bloqueada).
        num_hops: Número de saltos del path asignado.
        bitrate_gbps: Tasa de bits solicitada.
        start_slot: Slot inicial asignado (-1 si bloqueada).
        num_slots: Cantidad de slots asignados (0 si bloqueada).
        path: Lista de nodos del path asignado (vacía si bloqueada).
    """

    demand_id: int
    accepted: bool
    path_length_km: float = 0.0
    gsnr_db: float = 0.0
    osnr_db: float = 0.0
    num_hops: int = 0
    bitrate_gbps: float = 0.0
    start_slot: int = -1
    num_slots: int = 0
    path: List[str] = field(default_factory=list)


# ──────────────────────────────────────────────────────────────────────────────
# Colector de métricas
# ──────────────────────────────────────────────────────────────────────────────

class MetricsCollector:
    """Recopila y calcula métricas de evaluación del simulador RSA.

    Mantiene un registro de todos los eventos de asignación/bloqueo
    y puede calcular cualquier métrica en el instante actual.

    Atributos:
        _events: Lista de eventos de asignación.
        _spectrum: Referencia al SpectrumManager para métricas instantáneas.
        _total_demanded: Número total de demandas procesadas.
        _total_accepted: Número de demandas aceptadas.
        _total_blocked: Número de demandas bloqueadas.
    """

    def __init__(self, spectrum: Optional[SpectrumManager] = None) -> None:
        """Inicializa el colector de métricas.

        Args:
            spectrum: Referencia al SpectrumManager para métricas de espectro.
                Si es None, las métricas espectrales instantáneas no estarán
                disponibles (solo se usarán los datos de eventos).
        """
        self._spectrum: Optional[SpectrumManager] = spectrum
        self._events: List[AssignmentEvent] = []
        self._total_demanded: int = 0
        self._total_accepted: int = 0
        self._total_blocked: int = 0
        logger.debug("MetricsCollector inicializado.")

    # ──────────────────────────────────────────────────────────────────────────
    # Registro de eventos
    # ──────────────────────────────────────────────────────────────────────────

    def record_assignment(
        self,
        demand_id: int,
        accepted: bool,
        path_length_km: float = 0.0,
        gsnr_db: float = 0.0,
        osnr_db: float = 0.0,
        num_hops: int = 0,
        bitrate_gbps: float = 0.0,
        start_slot: int = -1,
        num_slots: int = 0,
        path: Optional[List[str]] = None,
    ) -> None:
        """Registra el resultado de un intento de asignación.

        Args:
            demand_id: ID de la demanda procesada.
            accepted: True si fue asignada, False si bloqueada.
            path_length_km: Longitud del path en km (0 si bloqueada).
            gsnr_db: GSNR en dB (0 si bloqueada).
            osnr_db: OSNR en dB (0 si bloqueada).
            num_hops: Número de saltos del path.
            bitrate_gbps: Bitrate de la demanda en Gbps.
            start_slot: Slot de inicio asignado (-1 si bloqueada).
            num_slots: Cantidad de slots asignados (0 si bloqueada).
            path: Lista de nodos del path asignado.
        """
        event = AssignmentEvent(
            demand_id=demand_id,
            accepted=accepted,
            path_length_km=path_length_km,
            gsnr_db=gsnr_db,
            osnr_db=osnr_db,
            num_hops=num_hops,
            bitrate_gbps=bitrate_gbps,
            start_slot=start_slot,
            num_slots=num_slots,
            path=path if path is not None else [],
        )
        self._events.append(event)
        self._total_demanded += 1

        if accepted:
            self._total_accepted += 1
        else:
            self._total_blocked += 1

    # ──────────────────────────────────────────────────────────────────────────
    # Métricas de demandas
    # ──────────────────────────────────────────────────────────────────────────

    def blocking_probability(self) -> float:
        """Fracción de demandas bloqueadas sobre el total procesado.

        Returns:
            Valor en [0.0, 1.0]. Retorna 0.0 si no hay demandas.
        """
        if self._total_demanded == 0:
            return 0.0
        return self._total_blocked / self._total_demanded

    def acceptance_rate(self) -> float:
        """Fracción de demandas aceptadas sobre el total procesado.

        Returns:
            Valor en [0.0, 1.0].
        """
        return 1.0 - self.blocking_probability()

    def avg_path_length(self) -> float:
        """Longitud media de los paths asignados (solo demandas aceptadas).

        Returns:
            Longitud media en km. Retorna 0.0 si no hay aceptadas.
        """
        accepted_events = [e for e in self._events if e.accepted and e.path_length_km > 0]
        if not accepted_events:
            return 0.0
        return sum(e.path_length_km for e in accepted_events) / len(accepted_events)

    def avg_gsnr(self) -> float:
        """GSNR medio de las demandas aceptadas (dB).

        Returns:
            GSNR medio en dB. Retorna 0.0 si no hay aceptadas.
        """
        accepted_events = [e for e in self._events if e.accepted and e.gsnr_db > 0]
        if not accepted_events:
            return 0.0
        return sum(e.gsnr_db for e in accepted_events) / len(accepted_events)

    def avg_osnr(self) -> float:
        """OSNR medio de las demandas aceptadas (dB).

        Returns:
            OSNR medio en dB. Retorna 0.0 si no hay aceptadas.
        """
        accepted_events = [e for e in self._events if e.accepted and e.osnr_db > 0]
        if not accepted_events:
            return 0.0
        return sum(e.osnr_db for e in accepted_events) / len(accepted_events)

    def avg_hops(self) -> float:
        """Número medio de saltos de las demandas aceptadas.

        Returns:
            Número medio de hops. Retorna 0.0 si no hay aceptadas.
        """
        accepted_events = [e for e in self._events if e.accepted and e.num_hops > 0]
        if not accepted_events:
            return 0.0
        return sum(e.num_hops for e in accepted_events) / len(accepted_events)

    def total_throughput_gbps(self) -> float:
        """Throughput total de las demandas aceptadas en Gbps.

        Returns:
            Suma de bitrates de las demandas aceptadas.
        """
        return sum(e.bitrate_gbps for e in self._events if e.accepted)

    # ──────────────────────────────────────────────────────────────────────────
    # Métricas espectrales (requieren SpectrumManager)
    # ──────────────────────────────────────────────────────────────────────────

    def spectral_utilization(self) -> float:
        """Fracción global de slots ocupados en toda la red.

        Requiere que se haya provisto un SpectrumManager en el constructor.

        Returns:
            Valor en [0.0, 1.0]. Retorna -1.0 si no hay SpectrumManager.
        """
        if self._spectrum is None:
            logger.warning("spectral_utilization requiere SpectrumManager.")
            return -1.0
        return self._spectrum.total_utilization()

    def spectral_fragmentation(self) -> float:
        """Índice de fragmentación global de la red.

        Calcula el promedio del índice de fragmentación de todos los enlaces.
        F=0 significa sin fragmentación; F=1 significa máxima fragmentación.

        Requiere que se haya provisto un SpectrumManager en el constructor.

        Returns:
            Valor en [0.0, 1.0]. Retorna -1.0 si no hay SpectrumManager.
        """
        if self._spectrum is None:
            logger.warning("spectral_fragmentation requiere SpectrumManager.")
            return -1.0
        return self._spectrum.total_fragmentation()

    # ──────────────────────────────────────────────────────────────────────────
    # Resumen completo
    # ──────────────────────────────────────────────────────────────────────────

    def get_summary(self) -> Dict[str, float]:
        """Calcula y retorna todas las métricas como un diccionario.

        Returns:
            Diccionario con todas las métricas. Las métricas espectrales
            tendrán valor -1.0 si no hay SpectrumManager.
        """
        summary = {
            # Métricas de demandas
            "total_demanded": float(self._total_demanded),
            "total_accepted": float(self._total_accepted),
            "total_blocked": float(self._total_blocked),
            "blocking_probability": self.blocking_probability(),
            "acceptance_rate": self.acceptance_rate(),
            "avg_path_length_km": self.avg_path_length(),
            "avg_gsnr_db": self.avg_gsnr(),
            "avg_osnr_db": self.avg_osnr(),
            "avg_hops": self.avg_hops(),
            "total_throughput_gbps": self.total_throughput_gbps(),
            # Métricas espectrales (requieren SpectrumManager)
            "spectral_utilization": self.spectral_utilization(),
            "spectral_fragmentation": self.spectral_fragmentation(),
        }
        return summary

    def log_summary(self) -> None:
        """Imprime el resumen de métricas usando el logger."""
        summary = self.get_summary()
        logger.info("═══ Resumen de métricas ═══")
        logger.info(
            "  Demandas procesadas : %d (aceptadas: %d, bloqueadas: %d)",
            int(summary["total_demanded"]),
            int(summary["total_accepted"]),
            int(summary["total_blocked"]),
        )
        logger.info("  Blocking Probability: %.4f (%.2f%%)",
                    summary["blocking_probability"],
                    summary["blocking_probability"] * 100)
        logger.info("  Longitud media ruta  : %.1f km", summary["avg_path_length_km"])
        logger.info("  GSNR medio           : %.2f dB", summary["avg_gsnr_db"])
        logger.info("  OSNR medio           : %.2f dB", summary["avg_osnr_db"])
        logger.info("  Throughput total     : %.1f Gbps", summary["total_throughput_gbps"])
        if summary["spectral_utilization"] >= 0:
            logger.info("  Utilización espectral: %.4f", summary["spectral_utilization"])
            logger.info("  Fragmentación        : %.4f", summary["spectral_fragmentation"])

    def reset(self) -> None:
        """Reinicia todos los contadores y eventos."""
        self._events.clear()
        self._total_demanded = 0
        self._total_accepted = 0
        self._total_blocked = 0
        logger.debug("MetricsCollector reseteado.")

    # ──────────────────────────────────────────────────────────────────────────
    # Propiedades de acceso rápido
    # ──────────────────────────────────────────────────────────────────────────

    @property
    def total_demanded(self) -> int:
        """Total de demandas procesadas."""
        return self._total_demanded

    @property
    def total_accepted(self) -> int:
        """Total de demandas aceptadas."""
        return self._total_accepted

    @property
    def total_blocked(self) -> int:
        """Total de demandas bloqueadas."""
        return self._total_blocked

    @property
    def events(self) -> List[AssignmentEvent]:
        """Lista completa de eventos de asignación (solo lectura)."""
        return list(self._events)
