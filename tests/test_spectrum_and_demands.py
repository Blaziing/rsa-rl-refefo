"""
Tests para los módulos de espectro, RSA y demandas (Etapas 4, 5).
"""

from __future__ import annotations

import pytest
import numpy as np

from src.spectrum import LinkSpectrum, SpectrumManager
from src.demands import DemandManager, Demand, PathInfo
from src.config import FLEX_GRID, DEMANDA_BASE_CSV, DEMANDAS_REFEFO_CSV


# ──────────────────────────────────────────────────────────────────────────────
# Tests Etapa 4: Modelo espectral
# ──────────────────────────────────────────────────────────────────────────────

class TestLinkSpectrum:
    """Tests para LinkSpectrum (estado de un solo enlace)."""

    def test_initial_state_all_free(self) -> None:
        """Al iniciar, todos los slots deben estar libres."""
        link = LinkSpectrum()
        assert np.all(link.slots == 0)
        assert link.occupancy() == 0.0

    def test_num_slots_is_304(self) -> None:
        """El enlace debe tener 304 slots."""
        link = LinkSpectrum()
        assert link.num_slots == FLEX_GRID.num_slots
        assert len(link.slots) == 304

    def test_allocate_and_check(self) -> None:
        """Asignar slots y verificar que quedan ocupados."""
        link = LinkSpectrum()
        assert link.allocate(start=10, length=4, demand_id=1)
        assert not link.is_available(10, 4)
        assert np.all(link.slots[10:14] == 1)
        assert np.all(link.slots[:10] == 0)

    def test_allocate_occupied_fails(self) -> None:
        """No se puede asignar sobre slots ya ocupados."""
        link = LinkSpectrum()
        link.allocate(10, 4, demand_id=1)
        assert not link.allocate(12, 4, demand_id=2)  # solapamiento

    def test_release_frees_slots(self) -> None:
        """Liberar slots debe dejarlos en 0."""
        link = LinkSpectrum()
        link.allocate(10, 4, demand_id=1)
        link.release(demand_id=1)
        assert link.is_available(10, 4)
        assert link.occupancy() == 0.0

    def test_find_contiguous_blocks_empty(self) -> None:
        """En un enlace vacío, debe haber un bloque de 304 slots."""
        link = LinkSpectrum()
        blocks = link.find_contiguous_blocks(4)
        assert len(blocks) >= 1
        assert blocks[0][0] == 0  # comienza en slot 0
        assert blocks[0][1] >= 304  # bloque de tamaño completo

    def test_find_contiguous_blocks_fragmented(self) -> None:
        """Con fragmentación, debe encontrar múltiples bloques."""
        link = LinkSpectrum()
        link.allocate(0, 10, demand_id=1)    # ocupa slots 0-9
        link.allocate(20, 10, demand_id=2)   # ocupa slots 20-29
        blocks = link.find_contiguous_blocks(4)
        # Debe haber bloques: [10-19], [30-303]
        starts = [b[0] for b in blocks]
        assert 10 in starts

    def test_fragmentation_index_full_free(self) -> None:
        """Un enlace completamente libre tiene fragmentación 0."""
        link = LinkSpectrum()
        assert link.fragmentation_index() == 0.0

    def test_fragmentation_index_after_fragmentation(self) -> None:
        """La fragmentación aumenta al crear "huecos" en el espectro."""
        link = LinkSpectrum()
        # Crear un patrón fragmentado
        link.allocate(50, 4, demand_id=1)   # hueco en el medio
        frag = link.fragmentation_index()
        assert frag > 0.0

    def test_occupancy_partial(self) -> None:
        """Verificar ocupación parcial."""
        link = LinkSpectrum()
        link.allocate(0, 152, demand_id=1)  # 152 de 304 slots = 50%
        assert abs(link.occupancy() - 0.5) < 0.01

    def test_boundary_slots(self) -> None:
        """Verificar asignación en los límites del espectro."""
        link = LinkSpectrum()
        assert link.allocate(300, 4, demand_id=1)   # slots 300-303 (último)
        assert not link.allocate(302, 4, demand_id=2)  # sale del rango

    def test_out_of_range_not_available(self) -> None:
        """Slots fuera de rango deben retornar False."""
        link = LinkSpectrum()
        assert not link.is_available(302, 4)   # 302+4=306 > 304
        assert not link.is_available(-1, 4)    # negativo


class TestSpectrumManager:
    """Tests para SpectrumManager (gestión de múltiples enlaces)."""

    @pytest.fixture
    def simple_network(self):
        """Red simple: A-B-C con 2 enlaces."""
        edges = [("A", "B"), ("B", "C")]
        return SpectrumManager(edges), edges

    def test_check_availability_empty(self, simple_network) -> None:
        """En red vacía, todos los paths deben ser disponibles."""
        sm, _ = simple_network
        assert sm.check_availability(["A", "B", "C"], 0, 4)

    def test_allocate_and_check_path(self, simple_network) -> None:
        """Asignar un path debe bloquear los slots en todos los enlaces."""
        sm, _ = simple_network
        assert sm.allocate_slots(["A", "B", "C"], 0, 4, demand_id=1)
        assert not sm.check_availability(["A", "B", "C"], 0, 4)

    def test_spectral_continuity_constraint(self, simple_network) -> None:
        """Si un enlace está ocupado, el path completo no debe estar disponible."""
        sm, _ = simple_network
        # Ocupar solo el enlace A-B
        sm.allocate_slots(["A", "B"], 0, 4, demand_id=1)
        # El path A-B-C no debe estar disponible en esos slots
        assert not sm.check_availability(["A", "B", "C"], 0, 4)

    def test_release_path(self, simple_network) -> None:
        """Liberar una demanda debe liberar todos los enlaces del path."""
        sm, _ = simple_network
        sm.allocate_slots(["A", "B", "C"], 10, 4, demand_id=5)
        sm.release_slots(demand_id=5)
        assert sm.check_availability(["A", "B", "C"], 10, 4)

    def test_find_contiguous_blocks_path(self, simple_network) -> None:
        """find_contiguous_blocks debe retornar bloques disponibles en todo el path."""
        sm, _ = simple_network
        sm.allocate_slots(["A", "B"], 0, 50, demand_id=1)  # solo enlace A-B
        blocks = sm.find_contiguous_blocks(["A", "B", "C"], 4)
        # Los bloques deben comenzar en slot 50 o posterior
        for start, _ in blocks:
            assert start >= 50, f"Bloque en slot {start} debería estar después de 50."

    def test_path_occupancy(self, simple_network) -> None:
        """La ocupación del path debe ser el promedio de los enlaces."""
        sm, _ = simple_network
        sm.allocate_slots(["A", "B"], 0, 152, demand_id=1)  # 50% en A-B
        # B-C libre → ocupación media del path A-B-C ≈ 25%
        occ = sm.get_path_occupancy(["A", "B", "C"])
        assert abs(occ - 0.25) < 0.02

    def test_reset_clears_all(self, simple_network) -> None:
        """reset() debe liberar todos los slots."""
        sm, _ = simple_network
        sm.allocate_slots(["A", "B", "C"], 0, 100, demand_id=1)
        sm.reset()
        assert sm.check_availability(["A", "B", "C"], 0, 100)
        assert sm.total_utilization() == 0.0


# ──────────────────────────────────────────────────────────────────────────────
# Tests Etapa 5: Demandas
# ──────────────────────────────────────────────────────────────────────────────

class TestDemandManager:
    """Tests para la carga de demandas."""

    @pytest.fixture(scope="class")
    def dm_refefo(self):
        """DemandManager con solo demandas REFEFO."""
        return DemandManager(
            load_base=False,
            load_refefo=True,
            shuffle=False,
        )

    @pytest.fixture(scope="class")
    def dm_base(self):
        """DemandManager con solo demandas base."""
        return DemandManager(
            load_base=True,
            load_refefo=False,
            shuffle=False,
        )

    def test_refefo_has_demands(self, dm_refefo) -> None:
        """Demandas REFEFO deben cargar correctamente."""
        assert len(dm_refefo) > 0

    def test_base_has_demands(self, dm_base) -> None:
        """Demandas base deben cargar correctamente si existe el archivo."""
        from src.config import DEMANDA_BASE_CSV
        if DEMANDA_BASE_CSV.exists():
            assert len(dm_base) > 0
            assert len(dm_base) <= 512  # 512 filas en el CSV
        else:
            pytest.skip("Demanda_Base.csv no existe en data/")

    def test_demand_has_required_fields(self, dm_refefo) -> None:
        """Cada demanda debe tener source, destination y bitrate."""
        for demand in dm_refefo.demands[:10]:
            assert demand.source != ""
            assert demand.destination != ""
            assert demand.bitrate in [100.0, 200.0, 300.0, 400.0]

    def test_refefo_demands_have_paths(self, dm_refefo) -> None:
        """Demandas REFEFO deben tener k-paths pre-calculados."""
        demands_with_paths = [d for d in dm_refefo.demands if d.has_precomputed_paths()]
        assert len(demands_with_paths) > 0

    def test_iterator_works(self, dm_refefo) -> None:
        """El iterador debe recorrer todas las demandas."""
        count = 0
        dm_refefo.reset()
        for d in dm_refefo:
            count += 1
        assert count == len(dm_refefo)

    def test_reset_restarts_iterator(self, dm_refefo) -> None:
        """reset() debe reiniciar el iterador."""
        dm_refefo.reset()
        first_demand = next(iter(dm_refefo))
        dm_refefo.reset()
        first_demand_again = next(iter(dm_refefo))
        assert first_demand.demand_id == first_demand_again.demand_id

    def test_unique_demand_ids(self, dm_refefo) -> None:
        """Todos los demand_id deben ser únicos."""
        ids = [d.demand_id for d in dm_refefo.demands]
        assert len(ids) == len(set(ids)), "demand_ids no son únicos."

    def test_path_info_fields(self, dm_refefo) -> None:
        """PathInfo debe tener todos los campos necesarios."""
        for demand in dm_refefo.demands[:5]:
            for pi in demand.precomputed_paths:
                assert pi.k_index >= 1
                assert len(pi.path_direct) > 0
                assert isinstance(pi.gsnr_db, float)
