"""Live TPSA geomechanics arrays of BlackOilTpsaSimulator.

The deck test_data/TPSA_BO/TPSA_BO.DATA is two cells in x with MECH and MECHSOLV TPSA,
three-phase black-oil and fully water-filled (the water-only example tests/tpsa_ex.data with
dead oil and dry gas added), injecting water for two one-day timesteps.

Reference values: the installed flow 2026.10 (/usr/bin/flow), run on the same deck as
``flow TPSA_BO.DATA --output-dir=out --enable-opm-rst-file=true``, report step 1 (day 2) of
out/TPSA_BO.UNRST, read with opm.io.ecl.ERst. The file stores single precision and METRIC
units (bar, m); the live arrays are double precision in the same deck units, so they are
compared at float32 precision. They equal the values of the water-only example.

Each case runs in a subprocess, as test_time_stepping_api.py does, so every simulator gets a
fresh MPI and parameter state.
"""

import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

TPSA_NAMES = (
    "STRESSXX", "STRESSYY", "STRESSZZ", "STRESSYZ", "STRESSXZ", "STRESSXY",
    "DISPX", "DISPY", "DISPZ", "SPRES",
)

# Report step 1 of the flow 2026.10 restart file (see the module docstring).
REFERENCE = {
    "STRESSXX": [1.5076963, 1.4860637],    # bar
    "DISPX": [5.050213e-06, 1.6834044e-06],  # m
    "SPRES": [-1.5268314, -1.4764962],     # bar
}


def _run(script, cwd):
    """Run one Python script in a subprocess; fail with its output on error."""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=cwd,
        env=os.environ.copy(),
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        raise AssertionError(
            f"subprocess failed ({result.returncode}):\n{result.stdout[-4000:]}\n{result.stderr[-4000:]}"
        )
    return result


class TestTpsaLiveApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_dir = Path(os.path.dirname(__file__))
        cls.data_dir_tpsa = test_dir.parent.joinpath("test_data/TPSA_BO")
        cls.data_dir_bo = test_dir.parent.joinpath("test_data/SPE1CASE1a")

    def test_tpsa_arrays_zero_at_start_and_equal_flow_restart_at_end(self):
        with tempfile.TemporaryDirectory() as output_dir:
            script = textwrap.dedent(f"""
                import numpy as np
                from opm.simulators import BlackOilTpsaSimulator

                names = {TPSA_NAMES!r}
                reference = {REFERENCE!r}
                sim = BlackOilTpsaSimulator("TPSA_BO.DATA", args=["--output-dir={output_dir}"])
                sim.setup_mpi(init=True, finalize=True)
                assert sim.step_init() == 0

                available = set(sim.available_live_cell_arrays())
                for name in names:
                    assert name in available, name

                # TPSA has no initial stress or displacement: all zero before the first step.
                initial = sim.get_live_cell_arrays(names)
                for name in names:
                    values = np.asarray(initial[name])
                    assert values.shape == (2,), (name, values.shape)
                    assert np.all(values == 0.0), (name, values)

                steps = 0
                while sim.advance_converged_timestep():
                    steps += 1
                assert steps == 2, steps

                final = sim.get_live_cell_arrays(names)
                for name, expected in reference.items():
                    actual = np.asarray(final[name])
                    # The reference is float32 on file: compare at that precision.
                    assert np.allclose(actual.astype(np.float32), np.float32(expected),
                                       rtol=1e-6, atol=0.0), (name, actual, expected)
                # The one-name getter gives the same array as the several-name getter.
                for name in names:
                    assert np.array_equal(sim.get_live_cell_array(name), final[name]), name
                sim.step_cleanup()
            """)
            _run(script, self.data_dir_tpsa)

    def test_blackoil_simulator_offers_no_tpsa_arrays(self):
        with tempfile.TemporaryDirectory() as output_dir:
            script = textwrap.dedent(f"""
                from opm.simulators import BlackOilSimulator

                names = {TPSA_NAMES!r}
                sim = BlackOilSimulator(
                    "SPE1CASE1.DATA",
                    args=["--linear-solver=ilu0", "--output-dir={output_dir}"],
                )
                sim.setup_mpi(init=True, finalize=True)
                sim.step_init()
                available = set(sim.available_live_cell_arrays())
                assert not available.intersection(names), available.intersection(names)
                try:
                    sim.get_live_cell_arrays(("STRESSXX",))
                except KeyError as err:
                    assert "Unknown live cell array: STRESSXX" in str(err), err
                else:
                    raise AssertionError("BlackOilSimulator returned STRESSXX")
                sim.step_cleanup()
            """)
            _run(script, self.data_dir_bo)

    def test_blackoil_simulator_on_tpsa_deck_reports_failed_setup(self):
        # The plain class has EnableMech false: FlowProblemBlackoil throws for a TPSA deck, and
        # step_init() returns the failure code instead of raising.
        with tempfile.TemporaryDirectory() as output_dir:
            script = textwrap.dedent(f"""
                from opm.simulators import BlackOilSimulator

                sim = BlackOilSimulator("TPSA_BO.DATA", args=["--output-dir={output_dir}"])
                sim.setup_mpi(init=True, finalize=True)
                assert sim.step_init() != 0
            """)
            _run(script, self.data_dir_tpsa)


if __name__ == "__main__":
    unittest.main()
