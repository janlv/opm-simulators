/*
  Copyright 2026 Equinor ASA.

  This file is part of the Open Porous Media project (OPM).

  OPM is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  OPM is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with OPM.  If not, see <http://www.gnu.org/licenses/>.
*/
#ifndef OPM_PY_LIVE_COMPOSITIONAL_WELLS_HEADER_INCLUDED
#define OPM_PY_LIVE_COMPOSITIONAL_WELLS_HEADER_INCLUDED

#include <opm/input/eclipse/Schedule/Schedule.hpp>
#include <opm/input/eclipse/Schedule/Well/Well.hpp>
#include <opm/input/eclipse/Schedule/Well/WellConnections.hpp>
#include <opm/simulators/flow/python/PyLiveReservoirData.hpp>

#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace Opm::Pybind {

// Live well topology and water rates of the compositional well model (CompWellModel), with
// the payload keys, order, units (SI) and signs of the black-oil getLiveBlackOilWellTopology()
// and getLiveBlackOilWellRates() in PyLiveReservoirData_impl.hpp.
//
// Where the values come from:
// - Wells: CompWellModel::wellState(), one SingleCompWellState per schedule well of the current
//   report step, in that order (CompWellState::init). Its connection_data holds the OPEN
//   connections in active cells, in the order of the well's connection list.
// - Live wells: the CompWell objects of the well model (begin()/end()), the wells whose
//   equations the reservoir assembly takes (CompWellModel::createWellContainer: not SHUT, and
//   not STOPped without crossflow). Every other well reports zero completion rates, as a black-oil
//   well without a live well object does.
// - Completion water rates (CompWell::updateConnectionQuantities, called at the end of the well
//   iterations of every Newton iteration, so at the converged state the reservoir equations
//   took the same connection rates as sources): the "surface" rate is the connection's water
//   mass rate over the water DENSITY of the well's PVT region (the first connection cell), the
//   "reservoir" rate the same mass rate over the water density of the connection cell. OPM
//   stores both positive into the reservoir; they are negated here, production positive.
// - Well water rates: the surface rate is the well state's surface water rate (WWIR and WWPR of
//   the summary come from it, CompWellState::report); the well state has no reservoir rate, so
//   the reservoir rate is the sum of the well's completion reservoir rates.
template<class TypeTag>
struct PyLiveCompositionalWells
{
    using Simulator = GetPropType<TypeTag, Properties::Simulator>;
    using FluidSystem = GetPropType<TypeTag, Properties::FluidSystem>;

    static constexpr int num_phases = FluidSystem::numPhases;
    static constexpr int water_phase_idx = FluidSystem::waterPhaseIdx;

    // Whether the well model assembles the equations of the well, see the comment above.
    static bool isLiveWell(const Simulator& simulator, const std::string& well_name)
    {
        const auto& well_model = simulator.problem().wellModel();
        for (const auto& well : well_model) {
            if (well->name() == well_name) {
                return true;
            }
        }
        return false;
    }

    static py::dict getLiveWellTopology(const Simulator& simulator)
    {
        const auto& well_state = simulator.problem().wellModel().wellState();
        const auto& schedule = simulator.vanguard().schedule();
        const auto report_step = simulator.episodeIndex();
        const auto num_wells = well_state.size();
        std::size_t num_perfs = 0;
        for (std::size_t well_index = 0; well_index < num_wells; ++well_index) {
            num_perfs += well_state.well(well_index).connection_data.cell_index.size();
        }

        py::tuple well_names(num_wells);
        auto perf_well_index = LiveReservoirDataDetail::makeArray<long long>(num_perfs);
        auto perf_i = LiveReservoirDataDetail::makeArray<long long>(num_perfs);
        auto perf_j = LiveReservoirDataDetail::makeArray<long long>(num_perfs);
        auto perf_k = LiveReservoirDataDetail::makeArray<long long>(num_perfs);
        auto perf_connxt = LiveReservoirDataDetail::makeArray<long long>(num_perfs);
        auto perf_ecl_index = LiveReservoirDataDetail::makeArray<long long>(num_perfs);
        auto perf_well_index_mut = perf_well_index.template mutable_unchecked<1>();
        auto perf_i_mut = perf_i.template mutable_unchecked<1>();
        auto perf_j_mut = perf_j.template mutable_unchecked<1>();
        auto perf_k_mut = perf_k.template mutable_unchecked<1>();
        auto perf_connxt_mut = perf_connxt.template mutable_unchecked<1>();
        auto perf_ecl_index_mut = perf_ecl_index.template mutable_unchecked<1>();

        std::size_t perf_offset = 0;
        for (std::size_t well_index = 0; well_index < num_wells; ++well_index) {
            const auto& ws = well_state.well(well_index);
            well_names[well_index] = py::cast(ws.name);
            const auto& conn_data = ws.connection_data;
            // CompWell has no multi-segment wells, so the completions form the linear chain
            // of a standard well (each completion's parent is the one before it).
            const auto connxt = LiveReservoirDataDetail::linearCompletionConnxt(conn_data.cell_index.size());
            // The connection data keeps no index into the well's connection list (the black-oil
            // perf_data.ecl_index); it is the position of the connection with the same global
            // cell in that list (a well has one connection per cell), the list the well model
            // built the connection data from at this report step.
            const auto& connections = schedule.getWell(ws.name, report_step).getConnections();
            for (std::size_t perf_index = 0; perf_index < conn_data.cell_index.size(); ++perf_index, ++perf_offset) {
                std::array<int, 3> coords{};
                simulator.vanguard().cartesianCoordinate(conn_data.cell_index[perf_index], coords);
                perf_well_index_mut(perf_offset) = static_cast<long long>(well_index);
                perf_i_mut(perf_offset) = coords[0];
                perf_j_mut(perf_offset) = coords[1];
                perf_k_mut(perf_offset) = coords[2];
                perf_connxt_mut(perf_offset) = connxt[perf_index];
                long long ecl_index = -1;
                for (std::size_t conn_index = 0; conn_index < connections.size(); ++conn_index) {
                    if (connections[conn_index].global_index() == conn_data.global_index[perf_index]) {
                        ecl_index = static_cast<long long>(conn_index);
                        break;
                    }
                }
                perf_ecl_index_mut(perf_offset) = ecl_index;
            }
        }

        py::dict result;
        result["well_names"] = well_names;
        result["perf_well_index"] = perf_well_index;
        result["perf_i"] = perf_i;
        result["perf_j"] = perf_j;
        result["perf_k"] = perf_k;
        result["perf_connxt"] = perf_connxt;
        result["perf_ecl_index"] = perf_ecl_index;
        return result;
    }

    static py::dict getLiveWellRates(const Simulator& simulator)
    {
        const auto& well_state = simulator.problem().wellModel().wellState();
        const auto num_wells = well_state.size();
        std::size_t num_perfs = 0;
        for (std::size_t well_index = 0; well_index < num_wells; ++well_index) {
            num_perfs += well_state.well(well_index).connection_data.cell_index.size();
        }

        auto well_is_open = LiveReservoirDataDetail::makeArray<bool>(num_wells);
        auto well_is_injector = LiveReservoirDataDetail::makeArray<bool>(num_wells);
        auto well_water_surface_rate = LiveReservoirDataDetail::makeArray<double>(num_wells);
        auto well_water_reservoir_rate = LiveReservoirDataDetail::makeArray<double>(num_wells);
        auto well_is_open_mut = well_is_open.template mutable_unchecked<1>();
        auto well_is_injector_mut = well_is_injector.template mutable_unchecked<1>();
        auto well_rate_mut = well_water_surface_rate.template mutable_unchecked<1>();
        auto well_reservoir_rate_mut = well_water_reservoir_rate.template mutable_unchecked<1>();

        auto perf_water_surface_rate = LiveReservoirDataDetail::makeArray<double>(num_perfs);
        auto perf_water_reservoir_rate = LiveReservoirDataDetail::makeArray<double>(num_perfs);
        auto perf_rate_mut = perf_water_surface_rate.template mutable_unchecked<1>();
        auto perf_reservoir_rate_mut = perf_water_reservoir_rate.template mutable_unchecked<1>();

        std::size_t perf_offset = 0;
        for (std::size_t well_index = 0; well_index < num_wells; ++well_index) {
            const auto& ws = well_state.well(well_index);
            // Open as the restart file reports it (CompWellState::report): OPEN and not
            // stopped at its BHP limit.
            well_is_open_mut(well_index) = ws.status == WellStatus::OPEN && !ws.stopped;
            well_is_injector_mut(well_index) = !ws.producer;
            // Surface rates are negative for production in the well state; production positive here.
            well_rate_mut(well_index) = -ws.surface_phase_rates[water_phase_idx];

            const bool live = isLiveWell(simulator, ws.name);
            const auto& conn_data = ws.connection_data;
            double well_reservoir_rate = 0.0;
            for (std::size_t perf_index = 0; perf_index < conn_data.cell_index.size(); ++perf_index, ++perf_offset) {
                const auto slot = perf_index * num_phases + water_phase_idx;
                // A well the model does not assemble keeps the connection rates of its last
                // assembly in the well state, so they are zeroed here (see the struct comment).
                const double surface = live ? -conn_data.surface_phase_rates[slot] : 0.0;
                const double reservoir = live ? -conn_data.reservoir_phase_rates[slot] : 0.0;
                perf_rate_mut(perf_offset) = surface;
                perf_reservoir_rate_mut(perf_offset) = reservoir;
                well_reservoir_rate += reservoir;
            }
            well_reservoir_rate_mut(well_index) = well_reservoir_rate;
        }

        py::dict result;
        result["well_is_open"] = well_is_open;
        result["well_is_injector"] = well_is_injector;
        result["well_water_surface_rate"] = well_water_surface_rate;
        result["well_water_reservoir_rate"] = well_water_reservoir_rate;
        result["perf_water_surface_rate"] = perf_water_surface_rate;
        result["perf_water_reservoir_rate"] = perf_water_reservoir_rate;
        return result;
    }
};

} // namespace Opm::Pybind

#endif // OPM_PY_LIVE_COMPOSITIONAL_WELLS_HEADER_INCLUDED
