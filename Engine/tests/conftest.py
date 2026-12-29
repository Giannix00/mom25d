"""Tests that take 6 s or more on a workstation (2026-12-29, 8 threads) get the marker "slow": `pytest -m "not slow"` runs the
others, about a quarter of the time of all. GitHub runs these on pull requests (.github/workflows/tests.yml). Before a change to the
solver goes in, run all of them."""
import pytest

SLOW = {
    "test_adaptive.py": ["test_smooth_ports_and_adaptive_sweep"],
    "test_antipad.py": ["test_antipad_trend_vs_openems", "test_frill_capacitance_converges_and_falls_with_hole_size"],
    "test_aperture.py": ["test_coupling_compiled_equals_numpy", "test_dense_equals_hmatrix",
        "test_gcpw_over_slotted_plane_vs_2d_fd", "test_preconditioner_drops_weak_opening_entries"],
    "test_box.py": ["test_box_sweep_between_fills"],
    "test_edgefix.py": ["test_thick_line_vs_exact_bar"],
    "test_fast.py": ["test_dense_fill_matches_numpy", "test_hmatrix_fill_matches_numpy"],
    "test_freqinterp.py": ["test_interpolated_sweep_matches_exact"],
    "test_gcpw.py": ["test_gcpw_ports_vs_openems"],
    "test_hmatrix.py": ["test_matvec_matches_dense", "test_s_matches_dense"],
    "test_internal_ports.py": ["test_via_port_at_a_top_plane", "test_via_port_hole_compressed_solvers"],
    "test_materials.py": ["test_dispersion_reaches_every_part"],
    "test_metal_in_void.py": ["test_island_line_two_lengths_vs_fd", "test_island_terminations", "test_low_frequency_and_impedance",
        "test_same_line_in_meshed_copper", "test_solver_methods_agree"],
    "test_mom25d.py": ["test_ground_plane_loss_matches_direct_integral"],
    "test_pairs.py": ["test_adaptive_sweep_with_pairs"],
    "test_pfft.py": ["test_near_couplings_are_filled_where_interpolation_fails",
        "test_near_couplings_interpolated_over_frequency", "test_preconditioner_iterations_at_low_frequency",
        "test_preconditioner_of_a_nearby_frequency", "test_s_matches_dense", "test_thick_gcpw_with_vias", "test_thick_metal",
        "test_two_levels_apart"],
    "test_port_checks.py": ["test_interpolated_sweep_from_low_frequency"],
    "test_regressions_mesh_planes.py": ["test_full_opening_matches_no_plane"],
    "test_thick.py": ["test_thick_hmatrix_matches_dense"],
    "test_uneven.py": ["test_caged_via_vs_palace"],
    "test_viawave.py": ["test_caged_via_vs_openems", "test_compressed_solvers_match_dense",
        "test_no_charge_left_in_loops_through_filaments", "test_thick_stitched_line_pair_vs_palace",
        "test_vias_beside_all_copper", "test_vias_in_a_box"],
}


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: takes 6 s or more (listed in conftest.py)")


def pytest_collection_modifyitems(items):
    for it in items:
        if it.originalname in SLOW.get(it.path.name, ()):
            it.add_marker(pytest.mark.slow)
