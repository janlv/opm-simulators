"""Live interface of the compositional classes CompositionalSimulator3 and CompositionalSimulator5.

They drive OPM's compositional simulator flow_comp (decks with COMPS and water) per converged
timestep, with the live methods, names, units (SI) and signs of BlackOilSimulator. Decks:
SIMPLE_COMP_WATERFLOOD, SWATINIT_FAULT_TRANMULT and NNC_SHORTCUT are copies of public decks of
opm-tests/compositional; COMP5_WATERFLOOD is a synthetic five-component deck written for these
tests (see its header).

The water basis of the "SURFACE" names is mass over the water DENSITY reference (see
waterMassBasisFactor in opm/simulators/flow/python/PyLiveReservoirData_impl.hpp). In that
basis the compositional water equation is a balance of RPORV * 1OVERBW * SWAT, so the live
arrays must close it in every cell and converged step to within the simulator's own Newton
criterion (test_compositional_water_balance_within_newton_tolerance).

Each simulator runs in a child process (MPI is initialised and finalised once per process).
The child prints one line "RESULT <json>", which the test reads.
"""

import json
import os
import struct
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

TEST_DATA = Path(os.path.dirname(__file__)).parent.joinpath("test_data")

# Class, Cartesian dimensions and simulator options of each deck. --enable-tuning=true is not
# used on SWATINIT_FAULT_TRANMULT: the deck has no TUNING keyword, and with the option the
# default minimum step of 0.1 day applies, below which the time-step control of flow_comp
# (the binary as well) proposes a step at the first report step and stops the run.
DECKS = {
    "SIMPLE_COMP_WATERFLOOD": ("CompositionalSimulator3", (30, 1, 1), ["--enable-tuning=true"]),
    "SWATINIT_FAULT_TRANMULT": ("CompositionalSimulator3", (8, 4, 6), []),
    "NNC_SHORTCUT": ("CompositionalSimulator3", (30, 1, 1), ["--enable-tuning=true"]),
    "COMP5_WATERFLOOD": ("CompositionalSimulator5", (30, 1, 1), ["--enable-tuning=true"]),
}

# Water DENSITY (kg/m3) of every deck above: the reference of the "SURFACE" basis.
WATER_REFERENCE_DENSITY = 1000.0

# Child script: run a deck to the end per converged timestep and close the water balance of
# every cell on the SURFACE names after each step,
#   d(RPORV * 1OVERBW * SWAT) + dt * (face outflow + NNC outflow + well production) = residual,
# with each I+/J+/K+ rate out of the cell holding it and into its Cartesian + neighbour, each
# NNC rate out of nnc1 and into nnc2, and each completion rate out of its cell (production
# positive). The compositional Newton method converges when |R| / V_bulk <= tol in every cell
# and equation (NonlinearSystemCompositional::reservoirResidualMetrics: R the residual in kg/s,
# V_bulk the bulk volume, equation weight 1), so the residual in standard m3 over the step can
# be at most tol * V_bulk * dt / rho_ref; "ratio" is the largest residual over that bound.
# It also records per step and well the sum of the completion surface rates and the well's own
# surface rate, for the summary check.
LIVE_RUN_SCRIPT = textwrap.dedent("""
    import json
    import sys
    import numpy as np
    import opm.simulators

    cls_name, deck, nx, ny, nz, rho_ref, newton_tol = json.loads(sys.argv[1])
    sim = getattr(opm.simulators, cls_name)(deck, args=sys.argv[2:])
    sim.setup_mpi(init=True, finalize=True)
    sim.step_init()

    cells = np.asarray(sim.get_active_to_global_cells())
    active_of = np.full(nx * ny * nz, -1)
    active_of[cells] = np.arange(cells.size)
    bulk = np.asarray(sim.get_cell_volumes())
    nnc = sim.get_live_nnc_topology()
    nnc1 = active_of[np.asarray(nnc["nnc1"]) - 1]
    nnc2 = active_of[np.asarray(nnc["nnc2"]) - 1]
    faces = (("WATER_SURFACE_FACE_RATE_I+", 1), ("WATER_SURFACE_FACE_RATE_J+", nx),
             ("WATER_SURFACE_FACE_RATE_K+", nx * ny))

    def water():
        a = sim.get_live_cell_arrays(("RPORV", "SWAT", "1OVERBW"))
        return np.asarray(a["RPORV"]) * np.asarray(a["SWAT"]) * np.asarray(a["1OVERBW"])

    before = water()
    elapsed = 0.0
    result = {"steps": 0, "max_abs": 0.0, "max_rel": 0.0, "ratio": 0.0, "wells": {}}
    while not sim.check_simulation_finished():
        assert sim.advance_converged_timestep()
        dt = sim.last_converged_timestep_seconds()
        elapsed += dt
        after = water()
        arrays = sim.get_live_cell_arrays(tuple(name for name, _ in faces))
        outflow = np.zeros(cells.size)
        for name, offset in faces:
            rate = np.asarray(arrays[name], dtype=float)
            holders = np.flatnonzero(rate)
            np.add.at(outflow, holders, rate[holders])
            np.add.at(outflow, active_of[cells[holders] + offset], -rate[holders])
        if nnc1.size:
            rate = np.asarray(sim.get_live_nnc_rates()["water_surface_rate"], dtype=float)
            np.add.at(outflow, nnc1, rate)
            np.add.at(outflow, nnc2, -rate)
        topology = sim.get_live_well_topology()
        if len(topology["well_names"]):
            rates = sim.get_live_well_rates()
            perf = np.asarray(rates["perf_water_surface_rate"], dtype=float)
            perf_cells = active_of[np.asarray(topology["perf_i"]) + nx * (
                np.asarray(topology["perf_j"]) + ny * np.asarray(topology["perf_k"]))]
            np.add.at(outflow, perf_cells, perf)
            perf_well = np.asarray(topology["perf_well_index"])
            well_rate = np.asarray(rates["well_water_surface_rate"], dtype=float)
            for n, name in enumerate(topology["well_names"]):
                result["wells"].setdefault(str(name), []).append(
                    [elapsed / 86400.0, dt / 86400.0, float(perf[perf_well == n].sum()),
                     float(well_rate[n])])
        residual = (after - before) + dt * outflow
        result["steps"] += 1
        result["max_abs"] = max(result["max_abs"], float(np.max(np.abs(residual))))
        result["max_rel"] = max(result["max_rel"],
                                float(np.max(np.abs(residual) / np.maximum(after, before))))
        result["ratio"] = max(result["ratio"], float(np.max(
            np.abs(residual) * rho_ref / (newton_tol * bulk * dt))))
        before = after
    sim.step_cleanup()
    print("RESULT " + json.dumps(result))
""")


def run_child(script, deck, argv):
    """Run `script` in a child process in the deck's folder and return its RESULT payload."""
    proc = subprocess.run(
        [sys.executable, "-c", script] + argv,
        cwd=TEST_DATA.joinpath(deck),
        env=os.environ.copy(),
        check=False,
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise AssertionError(f"{deck}: child failed\n{proc.stderr[-3000:]}")
    lines = [line for line in proc.stdout.splitlines() if line.startswith("RESULT ")]
    if not lines:
        raise AssertionError(f"{deck}: no RESULT line\n{proc.stdout[-2000:]}")
    return json.loads(lines[-1][len("RESULT "):])


def read_ecl_records(path):
    """(keyword, values) of every record of an ECLIPSE binary output file, in file order.

    Big-endian Fortran records: a 16-byte header (8-character name, element count, 4-character
    type), then the values in blocks of at most 1000 numbers or 105 strings. A reader of its own,
    because opm.io's ESmry and EclFile of this build return numeric arrays with stride 0 under
    NumPy 2 (every element reads as the first one).
    """
    data = Path(path).read_bytes()
    pos = 0

    def record():
        nonlocal pos
        (size,) = struct.unpack(">i", data[pos:pos + 4])
        payload = data[pos + 4:pos + 4 + size]
        pos += size + 8
        return payload

    records = []
    while pos < len(data):
        header = record()
        name = header[:8].decode().strip()
        count = struct.unpack(">i", header[8:12])[0]
        kind = header[12:16].decode()
        width = 8 if kind == "CHAR" else int(kind[1:]) if kind.startswith("C0") else None
        values = []
        while len(values) < count:
            block = record()
            if width is not None:
                values += [block[i:i + width].decode().strip() for i in range(0, len(block), width)]
            else:
                code = {"REAL": "f", "INTE": "i", "DOUB": "d", "LOGI": "i"}[kind]
                values += struct.unpack(f">{len(block) // struct.calcsize(code)}{code}", block)
        records.append((name, values))
    return records


def read_summary(base, vectors):
    """TIME (days) and the named vectors ("WWIR:INJ", ...) of base.SMSPEC/UNSMRY, per entry."""
    spec = dict(read_ecl_records(str(base) + ".SMSPEC"))
    names = spec.get("WGNAMES", spec.get("NAMES"))
    index = {f"{k}:{w}" if k.startswith("W") else k: n
             for n, (k, w) in enumerate(zip(spec["KEYWORDS"], names))}
    params = [values for name, values in read_ecl_records(str(base) + ".UNSMRY") if name == "PARAMS"]
    return {v: [p[index[v]] for p in params] for v in ("TIME",) + tuple(vectors)}


def run_live(deck, newton_tol, output_dir):
    cls_name, (nx, ny, nz), options = DECKS[deck]
    setup = json.dumps([cls_name, deck + ".DATA", nx, ny, nz, WATER_REFERENCE_DENSITY, newton_tol])
    args = [f"--output-dir={output_dir}", f"--newton-tolerance={newton_tol}"] + options
    return run_child(LIVE_RUN_SCRIPT, deck, [setup] + args)


class TestCompositionalAPI(unittest.TestCase):

    def test_compositional_classes_and_live_names(self):
        # Same methods and array names as BlackOilSimulator, less the fluid-state and
        # primary-variable methods of the black-oil family.
        script = textwrap.dedent("""
            import json
            import numpy as np
            from opm.simulators import BlackOilSimulator, CompositionalSimulator3

            live = {"setup_mpi", "step_init", "step_cleanup", "advance_converged_timestep",
                    "last_converged_timestep_seconds", "check_simulation_finished",
                    "available_live_cell_arrays", "get_live_cell_arrays",
                    "get_active_to_global_cells", "get_live_well_topology",
                    "get_live_well_rates", "get_live_nnc_topology", "get_live_nnc_rates"}
            assert live <= set(dir(CompositionalSimulator3))
            assert not hasattr(CompositionalSimulator3, "get_primary_variable")

            sim = CompositionalSimulator3("SIMPLE_COMP_WATERFLOOD.DATA",
                                          args=["--output-dir=" + __import__("sys").argv[1]])
            sim.setup_mpi(init=True, finalize=True)
            sim.step_init()
            initial = set(sim.available_live_cell_arrays())
            assert sim.advance_converged_timestep()
            names = set(sim.available_live_cell_arrays())
            arrays = sim.get_live_cell_arrays(tuple(sorted(names)))
            sizes = {name: int(np.asarray(arrays[name]).size) for name in names}
            finite = all(bool(np.all(np.isfinite(np.asarray(arrays[name])))) for name in names)
            rates = sim.get_live_well_rates()
            topology = sim.get_live_well_topology()
            print("RESULT " + json.dumps({
                "initial": sorted(initial), "names": sorted(names), "sizes": sizes,
                "finite": finite, "cells": int(np.asarray(sim.get_active_to_global_cells()).size),
                "well_names": [str(n) for n in topology["well_names"]],
                "topology_keys": sorted(topology.keys()), "rate_keys": sorted(rates.keys()),
                "perf_rates": [float(v) for v in rates["perf_water_surface_rate"]],
                "rporv": float(np.sum(arrays["RPORV"])),
                "inv_bw": [float(np.min(arrays["1OVERBW"])), float(np.max(arrays["1OVERBW"]))],
            }))
            sim.step_cleanup()
        """)
        with tempfile.TemporaryDirectory() as output_dir:
            result = run_child(script, "SIMPLE_COMP_WATERFLOOD", [output_dir])
        expected = {"RPORV", "PRESSURE", "SWAT", "SGAS", "SOIL", "TEMP", "TRANZ", "1OVERBW",
                    "WATER_RESERVOIR_FACE_RATE_I+", "WATER_RESERVOIR_FACE_RATE_J+",
                    "WATER_RESERVOIR_FACE_RATE_K+", "WATER_SURFACE_FACE_RATE_I+",
                    "WATER_SURFACE_FACE_RATE_J+", "WATER_SURFACE_FACE_RATE_K+"}
        self.assertEqual(set(result["names"]), expected)
        self.assertEqual(set(result["initial"]), expected - {n for n in expected if "FACE" in n})
        self.assertEqual(result["cells"], 30)
        self.assertTrue(all(size == 30 for size in result["sizes"].values()), result["sizes"])
        self.assertTrue(result["finite"])
        self.assertEqual(result["well_names"], ["INJ", "PROD"])
        self.assertEqual(result["topology_keys"], sorted(
            ["well_names", "perf_well_index", "perf_i", "perf_j", "perf_k", "perf_connxt",
             "perf_ecl_index"]))
        self.assertEqual(result["rate_keys"], sorted(
            ["well_is_open", "well_is_injector", "well_water_surface_rate",
             "well_water_reservoir_rate", "perf_water_surface_rate", "perf_water_reservoir_rate"]))
        # Production positive: the injector's completion rate is negative.
        self.assertLess(result["perf_rates"][0], 0.0)
        # RPORV: 30 cells of 10 m3 bulk volume at porosity 0.1, ROCK without compressibility.
        self.assertAlmostEqual(result["rporv"], 30.0, places=10)
        # 1OVERBW is b_w of PVTW (Bw 1.03 at 75 bar, compressibility 4e-5 per bar) at about
        # 150 bar: between 1/1.03 and 1/1.03 * exp(4e-5 * 100).
        self.assertGreater(result["inv_bw"][0], 1.0 / 1.03)
        self.assertLess(result["inv_bw"][1], 1.0 / 1.03 * 1.004)

    def test_compositional_water_balance_within_newton_tolerance(self):
        # Measured (largest residual over its Newton bound, all cells and converged steps;
        # largest residual in standard m3): at tolerance 1e-7 and 1e-10
        #   SIMPLE_COMP_WATERFLOOD  0.584 1.3e-4   0.900 1.9e-7
        #   SWATINIT_FAULT_TRANMULT 0.890 8.6      0.949 3.7e-3
        #   NNC_SHORTCUT            0.013 1.1e-7   0.000 5.0e-12
        #   COMP5_WATERFLOOD        0.738 1.6e-4   0.746 1.6e-7
        # A face, NNC or completion rate counted twice, left out or in another basis leaves a
        # residual of dt times that rate in two cells, orders of magnitude above the bound.
        for deck in DECKS:
            with self.subTest(deck=deck):
                with tempfile.TemporaryDirectory() as out_loose, \
                     tempfile.TemporaryDirectory() as out_tight:
                    loose = run_live(deck, 1.0e-7, out_loose)
                    tight = run_live(deck, 1.0e-10, out_tight)
                self.assertGreater(loose["steps"], 0)
                self.assertLessEqual(loose["ratio"], 1.0, loose)
                self.assertLessEqual(tight["ratio"], 1.0, tight)
                # Tightening the tolerance a thousandfold shrinks the residual by more than a
                # hundredfold (measured 650 to 20000): it is the Newton residual, not bookkeeping.
                self.assertLess(tight["max_abs"], loose["max_abs"] / 100.0, (loose, tight))

    def test_compositional_well_rates_match_summary(self):
        # Live well water rates against WWIR and WWPR of the summary file the same run writes,
        # at the converged steps that end a report step (the summary has one entry per report
        # step). SI m3/s, production positive, against SM3/DAY.
        #
        # - The well's own surface rate (well_water_surface_rate) is the value the summary
        #   reports (CompWellState::report), equal to single precision.
        # - The sum of its completion rates is the water the reservoir receives or gives up.
        #   It differs from the surface rate by the change of the water held in the wellbore
        #   over the step (CompWell::assembleSourceTerm: the wellbore of 21.6 litres,
        #   CompWell::wellbore_volume_, has a storage term), so by at most the wellbore volume
        #   over the step length. Measured: 7.6e-4 SM3/DAY (0.19 %) on the injector's first
        #   step of 0.1 day, 2.7e-3 (1.2 %; 2.9e-3, 2.0 % on COMP5_WATERFLOOD) on the producer
        #   at water breakthrough on day 45 (bound 8.6e-3 for its 2.5-day step), at most 5.5e-7
        #   relative on SWATINIT_FAULT_TRANMULT; the well rate itself agrees to 5e-8.
        wellbore_volume = 21.6e-3  # m3, CompWell::wellbore_volume_
        for deck in ("SIMPLE_COMP_WATERFLOOD", "SWATINIT_FAULT_TRANMULT", "COMP5_WATERFLOOD"):
            with self.subTest(deck=deck):
                with tempfile.TemporaryDirectory() as output_dir:
                    result = run_live(deck, 1.0e-10, output_dir)
                    summary = read_summary(
                        Path(output_dir).joinpath(deck),
                        [f"{v}:{w}" for w in result["wells"] for v in ("WWIR", "WWPR")])
                    time = summary["TIME"]
                    compared = 0
                    for well, series in result["wells"].items():
                        wwir = summary["WWIR:" + well]
                        wwpr = summary["WWPR:" + well]
                        for days, dt_days, perf_sum, well_rate in series:
                            n = min(range(len(time)), key=lambda i, d=days: abs(time[i] - d))
                            if abs(time[n] - days) > 1.0e-5 * max(days, 1.0):
                                continue  # a step inside a report step
                            compared += 1
                            reported = float(wwpr[n]) - float(wwir[n])
                            single = 1.0e-6 * abs(reported) + 1.0e-9
                            self.assertAlmostEqual(well_rate * 86400.0, reported, delta=single,
                                                   msg=(deck, well, days))
                            self.assertAlmostEqual(perf_sum * 86400.0, reported,
                                                   delta=wellbore_volume / dt_days + single,
                                                   msg=(deck, well, days))
                    self.assertGreater(compared, 0)
                    # The storage reading above, checked over the whole run: the completion
                    # sums less the well rates, summed over every converged step, are the water
                    # the wellbore has given up (standard m3), which can at no time exceed one
                    # wellbore volume of water (1OVERBW is below 1 in these decks). Measured at
                    # the end of SIMPLE_COMP_WATERFLOOD: producer 2.101e-2 m3 taken up (the
                    # wellbore full of water, 21.6 litres at 1OVERBW 0.972) of 59.5 m3 produced,
                    # injector 7.0e-5 m3 of 80 m3 injected. A completion rate read on another
                    # basis or sign than the well rate would grow with the produced volume.
                    for well, series in result["wells"].items():
                        stored = 0.0
                        for days, dt_days, perf_sum, well_rate in series:
                            stored += (perf_sum - well_rate) * dt_days * 86400.0
                            self.assertLessEqual(abs(stored), wellbore_volume, (deck, well, days))

    def test_compositional_fault_faces_only_in_nnc_rates(self):
        # The rule of test_blackoil_fault_faces_only_in_nnc_rates (test_time_stepping_api.py)
        # on the compositional class: a pair on OPM's output NNC list is reported only in
        # get_live_nnc_rates() (positive from nnc1 to nnc2), any other pair of Cartesian
        # neighbours only in the I+/J+/K+ array of the cell with the smaller Cartesian index.
        #
        # SWATINIT_FAULT_TRANMULT: 8 x 4 x 6, the eastern block (i >= 4, zero-based) lies half a
        # layer deeper, so the western cell (3, j, k+1) touches both its Cartesian I+ neighbour
        # (4, j, k+1) and the eastern cell (4, j, k) one layer up. The second is an NNC with the
        # eastern cell as nnc1 (smaller Cartesian index) and the western cell as nnc2: the
        # "cell2 end" of a pair, where OPM's restart flows (FLRWATI+) put the NNC rate into the
        # I+ slot by the face's direction id. EDITNNC closes three of the twenty pairs.
        script = textwrap.dedent("""
            import json
            import sys
            import numpy as np
            from opm.simulators import CompositionalSimulator3

            nx, ny, nz = 8, 4, 6
            rho_ref, newton_tol = 1000.0, 1.0e-10
            sim = CompositionalSimulator3(
                "SWATINIT_FAULT_TRANMULT.DATA",
                args=["--output-dir=" + sys.argv[1], f"--newton-tolerance={newton_tol}"])
            sim.setup_mpi(init=True, finalize=True)
            sim.step_init()

            cells = np.asarray(sim.get_active_to_global_cells())
            active_of = np.full(nx * ny * nz, -1)
            active_of[cells] = np.arange(cells.size)
            bulk = np.asarray(sim.get_cell_volumes())

            def ijk(g):
                return [int(g % nx), int((g // nx) % ny), int(g // (nx * ny))]

            topology = sim.get_live_nnc_topology()
            nnc1 = np.asarray(topology["nnc1"]) - 1  # one-based Cartesian indices
            nnc2 = np.asarray(topology["nnc2"]) - 1
            pairs = [[ijk(a), ijk(b)] for a, b in zip(nnc1, nnc2)]
            fault_cells = np.unique(np.concatenate([active_of[nnc1], active_of[nnc2]]))

            def water():
                a = sim.get_live_cell_arrays(("RPORV", "SWAT", "1OVERBW"))
                return np.asarray(a["RPORV"]) * np.asarray(a["SWAT"]) * np.asarray(a["1OVERBW"])

            names = ("WATER_SURFACE_FACE_RATE_I+", "WATER_SURFACE_FACE_RATE_J+",
                     "WATER_SURFACE_FACE_RATE_K+", "WATER_RESERVOIR_FACE_RATE_I+")
            offsets = (1, nx, nx * ny)
            max_surface = np.zeros(nnc1.size)
            max_reservoir = np.zeros(nnc1.size)
            same_as_nnc = 0
            ratio = 0.0
            before = water()
            while not sim.check_simulation_finished():
                assert sim.advance_converged_timestep()
                dt = sim.last_converged_timestep_seconds()
                after = water()
                faces = {n: np.asarray(v, dtype=float)
                         for n, v in sim.get_live_cell_arrays(names).items()}
                rates = sim.get_live_nnc_rates()
                surface = np.asarray(rates["water_surface_rate"], dtype=float)
                reservoir = np.asarray(rates["water_reservoir_rate"], dtype=float)
                max_surface = np.maximum(max_surface, np.abs(surface))
                max_reservoir = np.maximum(max_reservoir, np.abs(reservoir))
                # The I+ slot of the cell2 end holds the flow to its Cartesian neighbour, not
                # the NNC rate of the pair.
                for n in range(nnc1.size):
                    if surface[n] != 0.0 and abs(
                            faces["WATER_SURFACE_FACE_RATE_I+"][active_of[nnc2[n]]]) == abs(surface[n]):
                        same_as_nnc += 1
                # Water balance of the cells at the fault, as in LIVE_RUN_SCRIPT.
                outflow = np.zeros(cells.size)
                for name, offset in zip(names[:3], offsets):
                    rate = faces[name]
                    holders = np.flatnonzero(rate)
                    np.add.at(outflow, holders, rate[holders])
                    np.add.at(outflow, active_of[cells[holders] + offset], -rate[holders])
                np.add.at(outflow, active_of[nnc1], surface)
                np.add.at(outflow, active_of[nnc2], -surface)
                wells = sim.get_live_well_topology()
                perf = np.asarray(sim.get_live_well_rates()["perf_water_surface_rate"], dtype=float)
                np.add.at(outflow, active_of[np.asarray(wells["perf_i"]) + nx * (
                    np.asarray(wells["perf_j"]) + ny * np.asarray(wells["perf_k"]))], perf)
                residual = (after - before) + dt * outflow
                ratio = max(ratio, float(np.max(
                    np.abs(residual[fault_cells]) * rho_ref / (newton_tol * bulk[fault_cells] * dt))))
                before = after
            sim.step_cleanup()
            print("RESULT " + json.dumps({
                "pairs": pairs, "max_surface": max_surface.tolist(),
                "max_reservoir": max_reservoir.tolist(), "same_as_nnc": same_as_nnc,
                "ratio": ratio}))
        """)
        with tempfile.TemporaryDirectory() as output_dir:
            result = run_child(script, "SWATINIT_FAULT_TRANMULT", [output_dir])

        # (a) The geometry, as the simulator reports it: every NNC joins the eastern cell
        # (4, j, k) (nnc1) and the western cell (3, j, k+1) (nnc2), cells that are not
        # Cartesian neighbours; the twenty possible pairs less the three EDITNNC sets to zero.
        closed = [[[4, 0, 0], [3, 0, 1]], [[4, 0, 1], [3, 0, 2]], [[4, 1, 2], [3, 1, 3]]]
        expected = [[[4, j, k], [3, j, k + 1]] for k in range(5) for j in range(4)]
        expected = [pair for pair in expected if pair not in closed]
        self.assertEqual(sorted(result["pairs"]), sorted(expected))

        # (b) Water crosses the fault through every pair. Measured at newton tolerance 1e-10,
        # the largest |surface rate| of a pair over the run: 1.6e-6 to 4.5e-4 m3/s. The
        # threshold 1e-7 m3/s lies sixteen times below the smallest and far above the balance
        # residual over the step length (below 1e-9 m3/s), so it cannot be solver noise.
        threshold = 1.0e-7
        for pair, surface, reservoir in zip(result["pairs"], result["max_surface"],
                                            result["max_reservoir"]):
            self.assertGreater(surface, threshold, pair)
            self.assertGreater(reservoir, threshold, pair)

        # (c) The I+ slot of the cell2 end never holds the rate of its NNC.
        self.assertEqual(result["same_as_nnc"], 0)

        # (d) The cells at the fault close their water balance within the Newton bound
        # (measured largest ratio 0.27), which they could not with a fault rate counted twice
        # or not at all.
        self.assertLessEqual(result["ratio"], 1.0)

    def test_compositional_same_simulation_as_flow_comp(self):
        # A run driven from Python per converged timestep, reading the live arrays at every
        # step, against the flow_comp binary on the same deck and options: summary and restart
        # files equal at zero tolerance (compareECL). Needs a flow_comp binary and compareECL of
        # the same OPM sources, named by OPM_FLOW_COMP and OPM_COMPARE_ECL.
        flow_comp = os.environ.get("OPM_FLOW_COMP")
        compare_ecl = os.environ.get("OPM_COMPARE_ECL")
        if not flow_comp or not compare_ecl:
            self.skipTest("OPM_FLOW_COMP and OPM_COMPARE_ECL are not set")
        for deck, (_, _, options) in DECKS.items():
            with self.subTest(deck=deck):
                with tempfile.TemporaryDirectory() as out_python, \
                     tempfile.TemporaryDirectory() as out_binary:
                    run_live(deck, 1.0e-10, out_python)
                    subprocess.run(
                        [flow_comp, deck + ".DATA", f"--output-dir={out_binary}",
                         "--newton-tolerance=1e-10"] + options,
                        cwd=TEST_DATA.joinpath(deck), check=True, capture_output=True)
                    for kind in ("SMRY", "UNRST"):
                        proc = subprocess.run(
                            [compare_ecl, "-t", kind, str(Path(out_binary, deck)),
                             str(Path(out_python, deck)), "0", "0"],
                            check=False, text=True, capture_output=True)
                        self.assertEqual(proc.returncode, 0, (deck, kind, proc.stdout[-2000:]))


if __name__ == "__main__":
    unittest.main()
