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
#ifndef OPM_PY_LIVE_RESERVOIR_DATA_IMPL_HEADER_INCLUDED
#define OPM_PY_LIVE_RESERVOIR_DATA_IMPL_HEADER_INCLUDED

#include <dune/grid/common/rangegenerators.hh>

#include <opm/input/eclipse/EclipseState/Aquifer/AquiferConfig.hpp>
#include <opm/input/eclipse/EclipseState/Aquifer/NumericalAquifer/NumericalAquifers.hpp>
#include <opm/input/eclipse/EclipseState/Grid/NNC.hpp>
#include <opm/input/eclipse/Schedule/Well/Well.hpp>
#include <opm/common/utility/VoigtArray.hpp>
#include <opm/input/eclipse/Units/UnitSystem.hpp>
#include <opm/material/common/MathToolbox.hpp>
#include <opm/models/blackoil/blackoilproperties.hh>
#include <opm/models/common/multiphasebaseproperties.hh>
#include <opm/models/discretization/common/fvbaseproperties.hh>
#include <opm/models/utils/basicproperties.hh>
#include <opm/simulators/flow/python/PyLiveReservoirDataCache.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace py = pybind11;

namespace Opm::Pybind {

namespace LiveReservoirDataDetail {

inline void raisePythonError(PyObject* type, const std::string& message)
{
    PyErr_SetString(type, message.c_str());
    throw py::error_already_set();
}

template<class Value>
py::array_t<Value> makeArray(const std::size_t size)
{
    const std::vector<py::ssize_t> shape{static_cast<py::ssize_t>(size)};
    const std::vector<py::ssize_t> strides{static_cast<py::ssize_t>(sizeof(Value))};
    return py::array_t<Value>(shape, strides);
}

template<class Value>
py::array_t<Value> copyToArray(const std::vector<Value>& values)
{
    auto result = makeArray<Value>(values.size());
    auto result_mut = result.template mutable_unchecked<1>();
    for (std::size_t index = 0; index < values.size(); ++index) {
        result_mut(index) = values[index];
    }
    return result;
}

inline py::tuple tupleFromStrings(const std::vector<std::string>& values)
{
    py::tuple result(values.size());
    for (std::size_t index = 0; index < values.size(); ++index) {
        result[index] = py::cast(values[index]);
    }
    return result;
}


inline void validateCompletionConnxt(const std::string& well_name,
                                     const std::vector<long long>& connxt)
{
    const auto num_perf = connxt.size();
    std::vector<int> state(num_perf, 0);
    for (std::size_t index = 0; index < num_perf; ++index) {
        const auto parent = connxt[index];
        if (parent < 0 || parent > static_cast<long long>(num_perf)) {
            throw std::runtime_error(
                "Invalid live well completion topology for '" + well_name + "': parent index out of range.");
        }
    }

    for (std::size_t start = 0; start < num_perf; ++start) {
        std::size_t node = start;
        std::vector<std::size_t> path;
        while (state[node] == 0) {
            state[node] = 1;
            path.push_back(node);
            const auto parent = connxt[node];
            if (parent == 0) {
                break;
            }
            node = static_cast<std::size_t>(parent - 1);
        }
        if (state[node] == 1 && connxt[node] != 0) {
            throw std::runtime_error(
                "Invalid live well completion topology for '" + well_name + "': cycle detected.");
        }
        for (const auto visited : path) {
            state[visited] = 2;
        }
    }
}

inline std::vector<long long> linearCompletionConnxt(const std::size_t num_perf)
{
    std::vector<long long> connxt(num_perf, 0);
    for (std::size_t perf_index = 1; perf_index < num_perf; ++perf_index) {
        connxt[perf_index] = static_cast<long long>(perf_index);
    }
    return connxt;
}

template<class PerfData>
std::vector<long long> buildCompletionConnxt(const std::string& well_name,
                                             const Opm::Well& well,
                                             const PerfData& perf_data)
{
    auto connxt = linearCompletionConnxt(perf_data.size());
    if (!well.isMultiSegment()) {
        validateCompletionConnxt(well_name, connxt);
        return connxt;
    }

    const auto& connections = well.getConnections();
    const auto& segments = well.getSegments();
    std::unordered_map<int, std::size_t> segment_to_perf;
    std::vector<int> perf_segment(perf_data.size(), 0);
    for (std::size_t perf_index = 0; perf_index < perf_data.size(); ++perf_index) {
        const auto ecl_index = static_cast<std::size_t>(perf_data.ecl_index[perf_index]);
        const auto segment = connections[ecl_index].segment();
        perf_segment[perf_index] = segment;
        if (segment <= 0) {
            continue;
        }
        const auto [_, inserted] = segment_to_perf.emplace(segment, perf_index);
        if (!inserted) {
            throw std::runtime_error(
                "Cannot derive live completion tree for multi-segment well '" + well_name +
                "': multiple active completions share segment " + std::to_string(segment) + ".");
        }
    }

    std::fill(connxt.begin(), connxt.end(), 0);
    for (std::size_t perf_index = 0; perf_index < perf_data.size(); ++perf_index) {
        auto segment = perf_segment[perf_index];
        std::unordered_set<int> seen;
        while (segment > 0) {
            if (!seen.insert(segment).second) {
                throw std::runtime_error(
                    "Cannot derive live completion tree for multi-segment well '" + well_name +
                    "': segment outlet cycle detected.");
            }
            const auto segment_index = segments.segmentNumberToIndex(segment);
            const auto outlet_segment = segments[segment_index].outletSegment();
            if (outlet_segment <= 0) {
                break;
            }
            const auto parent_perf = segment_to_perf.find(outlet_segment);
            if (parent_perf != segment_to_perf.end()) {
                connxt[perf_index] = static_cast<long long>(parent_perf->second + 1);
                break;
            }
            segment = outlet_segment;
        }
    }

    validateCompletionConnxt(well_name, connxt);
    return connxt;
}

// Restatement of directVerticalNeighbors() in opm/simulators/flow/EclGenericWriter_impl.hpp
// (anonymous namespace, compiled only into EclGenericWriter.cpp, so not callable from here).
// Two cells with Cartesian indices small < large are direct vertical neighbours when they share
// (i, j), are more than one layer apart, and every Cartesian cell between them is inactive.
// `cartesianActive` is indexed by Cartesian cell and is nonzero for cells of the simulator grid
// (the writer's levelCartToLevelCompressed lookup). Keep the two in step.
inline bool directVerticalNeighbors(const std::size_t nx,
                                    const std::size_t ny,
                                    const std::vector<char>& cartesianActive,
                                    const std::size_t smallGlobalIndex,
                                    const std::size_t largeGlobalIndex)
{
    const auto layer = nx * ny;
    const auto i1 = smallGlobalIndex % nx;
    const auto j1 = (smallGlobalIndex / nx) % ny;
    const auto k1 = smallGlobalIndex / layer;
    const auto i2 = largeGlobalIndex % nx;
    const auto j2 = (largeGlobalIndex / nx) % ny;
    const auto k2 = largeGlobalIndex / layer;
    if (i1 != i2 || j1 != j2 || k2 <= k1 + 1) {
        return false;
    }
    for (auto gi = smallGlobalIndex + layer; gi < largeGlobalIndex; gi += layer) {
        if (cartesianActive[gi] != 0) {
            return false;
        }
    }
    return true;
}

// TPSA geomechanics arrays, under OPM's restart names (MechContainer.cpp and TpsaContainer.cpp
// in opm/simulators/flow register the same names, STRESS* and DISP* with the "XX", "YY", "ZZ",
// "YZ", "XZ", "XY" and "X", "Y", "Z" suffixes). Offered only by a simulator class built with
// EnableMech (BlackOilTpsaSimulator).
enum class TpsaArrayKind { Stress, Displacement, SolidPressure };

struct TpsaArray
{
    const char* name;
    TpsaArrayKind kind;
    VoigtIndex voigt;       // tensor component, for Stress
    std::size_t component;  // vector component 0, 1, 2 = x, y, z, for Displacement
};

inline constexpr std::array<TpsaArray, 10> tpsaArrays{{
    {"STRESSXX", TpsaArrayKind::Stress, VoigtIndex::XX, 0},
    {"STRESSYY", TpsaArrayKind::Stress, VoigtIndex::YY, 0},
    {"STRESSZZ", TpsaArrayKind::Stress, VoigtIndex::ZZ, 0},
    {"STRESSYZ", TpsaArrayKind::Stress, VoigtIndex::YZ, 0},
    {"STRESSXZ", TpsaArrayKind::Stress, VoigtIndex::XZ, 0},
    {"STRESSXY", TpsaArrayKind::Stress, VoigtIndex::XY, 0},
    {"DISPX", TpsaArrayKind::Displacement, VoigtIndex::XX, 0},
    {"DISPY", TpsaArrayKind::Displacement, VoigtIndex::XX, 1},
    {"DISPZ", TpsaArrayKind::Displacement, VoigtIndex::XX, 2},
    {"SPRES", TpsaArrayKind::SolidPressure, VoigtIndex::XX, 0},
}};

inline const TpsaArray* findTpsaArray(const std::string& name)
{
    for (const auto& array : tpsaArrays) {
        if (name == array.name) {
            return &array;
        }
    }
    return nullptr;
}

} // namespace LiveReservoirDataDetail

template<class TypeTag>
struct PyLiveReservoirData
{
    using Base = PyBaseSimulator<TypeTag>;
    using FluidSystem = GetPropType<TypeTag, Properties::FluidSystem>;

    static bool hasCompletedConvergedTimestep(const Base& self)
    {
        return self.getFlowMain().getConvergedTimestepCount() > 0;
    }

    static bool isWaterReservoirFaceRateName(const std::string& name)
    {
        return name == "WATER_RESERVOIR_FACE_RATE_I+" ||
               name == "WATER_RESERVOIR_FACE_RATE_J+" ||
               name == "WATER_RESERVOIR_FACE_RATE_K+";
    }

    static bool isWaterSurfaceFaceRateName(const std::string& name)
    {
        return name == "WATER_SURFACE_FACE_RATE_I+" ||
               name == "WATER_SURFACE_FACE_RATE_J+" ||
               name == "WATER_SURFACE_FACE_RATE_K+";
    }

    static void requireInitialized(const Base& self, const std::string& method)
    {
        if (!self.has_run_init_ || self.simulator_ == nullptr) {
            throw std::logic_error(method + "() called before step_init()");
        }
    }

    static void requireSerial(const Base& self, const std::string& method)
    {
        if (self.simulator_->vanguard().grid().comm().size() > 1) {
            LiveReservoirDataDetail::raisePythonError(
                PyExc_NotImplementedError,
                method + "() is only available for serial local OPM runs.");
        }
    }

    static void requireCompletedConvergedTimestep(const Base& self, const std::string& name)
    {
        if (!hasCompletedConvergedTimestep(self)) {
            LiveReservoirDataDetail::raisePythonError(
                PyExc_KeyError,
                name + " is only available after a completed converged timestep.");
        }
    }

    static const std::vector<int>& activeToGlobalCellVector(Base& self)
    {
        auto& cache = self.live_reservoir_data_cache_;
        if (cache.active_to_global_valid) {
            return cache.active_to_global;
        }

        const auto num_dof = self.simulator_->model().numGridDof();
        const auto& ecl_state = self.simulator_->vanguard().eclState();
        const auto& input_grid = ecl_state.getInputGrid();
        const auto& input_actnum = input_grid.getACTNUM();
        const auto global_porv = ecl_state.fieldProps().porv(true);

        cache.active_to_global.clear();
        cache.active_to_global.reserve(num_dof);
        const auto nx = input_grid.getNX();
        const auto ny = input_grid.getNY();
        for (std::size_t global_cell = 0; global_cell < input_actnum.size(); ++global_cell) {
            if (input_actnum[global_cell] == 0) {
                continue;
            }
            const auto i = global_cell % nx;
            const auto j = (global_cell / nx) % ny;
            const auto k = global_cell / (nx * ny);
            if (input_grid.cellActiveAfterMINPV(i, j, k, global_porv[global_cell])) {
                cache.active_to_global.push_back(static_cast<int>(global_cell));
            }
        }

        if (cache.active_to_global.size() != static_cast<std::size_t>(num_dof)) {
            throw std::runtime_error("Reconstructed active-cell map does not match live simulator arrays.");
        }
        if (std::unordered_set<int>(cache.active_to_global.begin(), cache.active_to_global.end()).size()
            != cache.active_to_global.size()) {
            throw std::runtime_error("Reconstructed active-cell map contains duplicate cells.");
        }
        cache.cartesian_active.assign(input_grid.getCartesianSize(), 0);
        for (const auto global_cell : cache.active_to_global) {
            cache.cartesian_active[static_cast<std::size_t>(global_cell)] = 1;
        }
        cache.active_to_global_valid = true;
        return cache.active_to_global;
    }

    static PyLiveReservoirDataCache& liveNncTopologyCache(Base& self)
    {
        auto& cache = self.live_reservoir_data_cache_;
        if (cache.nnc_topology_valid) {
            return cache;
        }

        const auto& output_nnc = self.simulator_->problem().eclWriter().getOutputNnc();
        if (output_nnc.size() > 1) {
            LiveReservoirDataDetail::raisePythonError(
                PyExc_NotImplementedError,
                "Live NNC export currently supports only main-grid NNC data.");
        }

        cache.nnc_pairs.clear();
        cache.nnc_output_index.clear();
        if (!output_nnc.empty()) {
            const auto& main_grid_nnc = output_nnc.front();
            cache.nnc_pairs.reserve(main_grid_nnc.size());
            cache.nnc_output_index.reserve(main_grid_nnc.size());
            for (std::size_t index = 0; index < main_grid_nnc.size(); ++index) {
                const auto pair = LiveReservoirCellPair{
                    main_grid_nnc[index].cell1,
                    main_grid_nnc[index].cell2,
                };
                cache.nnc_pairs.push_back(pair);
                cache.nnc_output_index[pair].push_back(index);
            }
        }
        cache.nnc_topology_valid = true;
        return cache;
    }

    // Water rate of every connection of the grid, each in exactly one place: the I+, J+ or K+
    // array of a cell, or the rate of an NNC pair.
    //
    // The split is the one OPM's writer makes for the transmissibilities
    // (EclGenericWriter::computeTrans_() and exportNncStructure_() in
    // opm/simulators/flow/EclGenericWriter_impl.hpp); keep the two in step:
    //   - a pair on the output NNC list is reported as its NNC rate and in no face array,
    //     whichever of its two cells is being visited;
    //   - any other pair of direct neighbours -- Cartesian index difference 1 (I), nx (J) or
    //     nx*ny (K), or the same column with only inactive cells between (the pinch-out
    //     connections, directVerticalNeighbors) -- is reported in the I+, J+ or K+ array of
    //     the cell with the smaller Cartesian index, where INIT has its TRANX, TRANY or TRANZ;
    //   - a face that is neither has a transmissibility the writer treats as zero (that is
    //     why it is not on the NNC list) and is in no array.
    // The face's own direction id must not choose the array. A face across a fault has the id
    // of the side of the cell it lies on, so by the id its rate lands in the I+/J+ slot that a
    // reader takes for the flow to the Cartesian neighbour, next to the same rate as an NNC.
    //
    // FLRWATI+/J+ of the restart file are not a reference for these arrays at fault cells
    // (FLRWATK+ and FLRWATN+ are). createFlows() in
    // opm/models/discretization/common/tpfalinearizer.hh goes by the direction id unless the
    // visited cell is cell1 of an NNC pair, so the cell2 end of a pair keeps the NNC rate in
    // its I+/J+ slot, and it appends the cell's boundary faces with zero flow, which clears
    // the slot of a cell whose + side is partly exposed at a fault.
    static const PyLiveReservoirDataCache& ensureWaterFluxCache(Base& self)
    {
        auto& cache = liveNncTopologyCache(self);
        const auto current_step = static_cast<std::size_t>(self.getFlowMain().getConvergedTimestepCount());
        if (cache.water_flux_valid && cache.water_flux_step == current_step) {
            return cache;
        }

        using ElementContext = GetPropType<TypeTag, Properties::ElementContext>;
        const auto& simulator = *self.simulator_;
        const auto num_dof = simulator.model().numGridDof();
        cache.water_face_i.assign(num_dof, 0.0);
        cache.water_face_j.assign(num_dof, 0.0);
        cache.water_face_k.assign(num_dof, 0.0);
        cache.water_surface_face_i.assign(num_dof, 0.0);
        cache.water_surface_face_j.assign(num_dof, 0.0);
        cache.water_surface_face_k.assign(num_dof, 0.0);
        cache.nnc_water_reservoir_rate.assign(cache.nnc_pairs.size(), 0.0);
        cache.nnc_water_surface_rate.assign(cache.nnc_pairs.size(), 0.0);

        const auto& active_to_global = activeToGlobalCellVector(self);
        const auto& cartesian_active = cache.cartesian_active;
        const auto& input_grid = simulator.vanguard().eclState().getInputGrid();
        const std::size_t nx = input_grid.getNX();
        const std::size_t ny = input_grid.getNY();
        ElementContext elem_ctx(simulator);
        constexpr auto time_idx = 0u;

        for (const auto& elem : elements(simulator.gridView())) {
            elem_ctx.updateStencil(elem);
            elem_ctx.updateAllIntensiveQuantities();
            elem_ctx.updateExtensiveQuantities(time_idx);

            const auto& stencil = elem_ctx.stencil(time_idx);
            for (unsigned scvf_idx = 0; scvf_idx < elem_ctx.numInteriorFaces(time_idx); ++scvf_idx) {
                const auto& face = stencil.interiorFace(scvf_idx);
                const auto interior_dof = elem_ctx.globalSpaceIndex(face.interiorIndex(), time_idx);
                const auto exterior_dof = elem_ctx.globalSpaceIndex(face.exteriorIndex(), time_idx);
                if (interior_dof >= active_to_global.size() || exterior_dof >= active_to_global.size()) {
                    throw std::runtime_error("Live face references an out-of-range active cell.");
                }
                const auto& ext_quants = elem_ctx.extensiveQuantities(scvf_idx, time_idx);
                const auto alpha = getValue(ext_quants.extrusionFactor()) * face.area();
                // Positive out of the visited (interior) cell.
                const auto face_rate = alpha * getValue(ext_quants.volumeFlux(FluidSystem::waterPhaseIdx));
                const auto upstream_dof = ext_quants.upstreamIndex(FluidSystem::waterPhaseIdx);
                const auto& upstream_quants = elem_ctx.intensiveQuantities(upstream_dof, time_idx);
                const auto inv_b = getValue(upstream_quants.fluidState().invB(FluidSystem::waterPhaseIdx));
                // Surface-equivalent rates are black-oil standard-volume water rates, not
                // physical surface-condition flow. OPM's native water tracers transport this
                // conserved water component as reservoir flux multiplied by upstream 1/Bw.
                const auto surface_face_rate = face_rate * inv_b;

                const auto interior_global = static_cast<std::size_t>(active_to_global[interior_dof]);
                const auto exterior_global = static_cast<std::size_t>(active_to_global[exterior_dof]);
                const auto lower_global = std::min(interior_global, exterior_global);
                const auto upper_global = std::max(interior_global, exterior_global);

                const auto entry = cache.nnc_output_index.find(
                    LiveReservoirCellPair{lower_global, upper_global});
                if (entry != cache.nnc_output_index.end()) {
                    // NNC rates are positive from cell1 to cell2 of the pair, and the list
                    // has the smaller Cartesian index as cell1.
                    const auto signed_rate = (interior_global == lower_global) ? face_rate : -face_rate;
                    const auto signed_surface_rate =
                        (interior_global == lower_global) ? surface_face_rate : -surface_face_rate;
                    for (const auto index : entry->second) {
                        cache.nnc_water_reservoir_rate[index] = signed_rate;
                        cache.nnc_water_surface_rate[index] = signed_surface_rate;
                    }
                    continue;
                }

                if (interior_global != lower_global) {
                    continue; // the other cell reports this face as its + face
                }
                const auto offset = upper_global - lower_global;
                if (offset == 1 && nx > 1) {
                    cache.water_face_i[interior_dof] = face_rate;
                    cache.water_surface_face_i[interior_dof] = surface_face_rate;
                }
                else if (offset == nx && ny > 1) {
                    cache.water_face_j[interior_dof] = face_rate;
                    cache.water_surface_face_j[interior_dof] = surface_face_rate;
                }
                else if (offset == nx * ny ||
                         LiveReservoirDataDetail::directVerticalNeighbors(
                             nx, ny, cartesian_active, lower_global, upper_global)) {
                    cache.water_face_k[interior_dof] = face_rate;
                    cache.water_surface_face_k[interior_dof] = surface_face_rate;
                }
            }
        }

        cache.water_flux_step = current_step;
        cache.water_flux_valid = true;
        return cache;
    }

    static py::dict getWaterReservoirFaceRateArrays(Base& self,
                                                    const bool want_i,
                                                    const bool want_j,
                                                    const bool want_k)
    {
        requireCompletedConvergedTimestep(self, "WATER_RESERVOIR_FACE_RATE_*");
        if (!FluidSystem::phaseIsActive(FluidSystem::waterPhaseIdx)) {
            LiveReservoirDataDetail::raisePythonError(
                PyExc_KeyError, "Water phase is inactive for reservoir face-rate export.");
        }

        const auto& cache = ensureWaterFluxCache(self);
        py::dict result;
        if (want_i) {
            result["WATER_RESERVOIR_FACE_RATE_I+"] = LiveReservoirDataDetail::copyToArray(cache.water_face_i);
        }
        if (want_j) {
            result["WATER_RESERVOIR_FACE_RATE_J+"] = LiveReservoirDataDetail::copyToArray(cache.water_face_j);
        }
        if (want_k) {
            result["WATER_RESERVOIR_FACE_RATE_K+"] = LiveReservoirDataDetail::copyToArray(cache.water_face_k);
        }
        return result;
    }

    static py::dict getWaterSurfaceFaceRateArrays(Base& self,
                                                  const bool want_i,
                                                  const bool want_j,
                                                  const bool want_k)
    {
        requireCompletedConvergedTimestep(self, "WATER_SURFACE_FACE_RATE_*");
        if (!FluidSystem::phaseIsActive(FluidSystem::waterPhaseIdx)) {
            LiveReservoirDataDetail::raisePythonError(
                PyExc_KeyError, "Water phase is inactive for surface-equivalent face-rate export.");
        }

        const auto& cache = ensureWaterFluxCache(self);
        py::dict result;
        if (want_i) {
            result["WATER_SURFACE_FACE_RATE_I+"] = LiveReservoirDataDetail::copyToArray(cache.water_surface_face_i);
        }
        if (want_j) {
            result["WATER_SURFACE_FACE_RATE_J+"] = LiveReservoirDataDetail::copyToArray(cache.water_surface_face_j);
        }
        if (want_k) {
            result["WATER_SURFACE_FACE_RATE_K+"] = LiveReservoirDataDetail::copyToArray(cache.water_surface_face_k);
        }
        return result;
    }

    static py::array_t<double> getDynamicPoreVolumeArray(Base& self)
    {
        requireInitialized(self, "RPORV");

        using ElementContext = GetPropType<TypeTag, Properties::ElementContext>;
        const auto& simulator = *self.simulator_;
        const auto num_dof = simulator.model().numGridDof();
        std::vector<double> rporv(num_dof, 0.0);
        ElementContext elem_ctx(simulator);
        constexpr auto time_idx = 0u;
        for (const auto& elem : elements(simulator.gridView())) {
            elem_ctx.updatePrimaryStencil(elem);
            elem_ctx.updatePrimaryIntensiveQuantities(time_idx);
            for (unsigned dof_idx = 0; dof_idx < elem_ctx.numPrimaryDof(time_idx); ++dof_idx) {
                const auto global_dof_idx = elem_ctx.globalSpaceIndex(dof_idx, time_idx);
                const auto porosity = getValue(elem_ctx.intensiveQuantities(dof_idx, time_idx).porosity());
                // Keep live RPORV aligned with OPM's report/output path. For compressible
                // rock, OPM's tracer storage uses dynamic intensive-quantity porosity, not
                // the static input porosity exposed through PyMaterialState.
                rporv[global_dof_idx] = simulator.model().dofTotalVolume(global_dof_idx) * porosity;
            }
        }
        return LiveReservoirDataDetail::copyToArray(rporv);
    }

    static py::array_t<double> getWaterInverseFormationVolumeFactorArray(Base& self)
    {
        requireInitialized(self, "1OVERBW");
        if (!FluidSystem::phaseIsActive(FluidSystem::waterPhaseIdx)) {
            LiveReservoirDataDetail::raisePythonError(PyExc_KeyError, "Water phase is inactive.");
        }

        using ElementContext = GetPropType<TypeTag, Properties::ElementContext>;
        const auto& simulator = *self.simulator_;
        const auto num_dof = simulator.model().numGridDof();
        std::vector<double> inv_b(num_dof, 0.0);
        ElementContext elem_ctx(simulator);
        constexpr auto time_idx = 0u;
        for (const auto& elem : elements(simulator.gridView())) {
            elem_ctx.updatePrimaryStencil(elem);
            elem_ctx.updatePrimaryIntensiveQuantities(time_idx);
            for (unsigned dof_idx = 0; dof_idx < elem_ctx.numPrimaryDof(time_idx); ++dof_idx) {
                const auto global_dof_idx = elem_ctx.globalSpaceIndex(dof_idx, time_idx);
                const auto& fs = elem_ctx.intensiveQuantities(dof_idx, time_idx).fluidState();
                inv_b[global_dof_idx] = getValue(fs.invB(FluidSystem::waterPhaseIdx));
            }
        }
        return LiveReservoirDataDetail::copyToArray(inv_b);
    }

    // Static Z transmissibility per active cell, the value OPM writes as INIT TRANZ.
    //
    // This restates the TRANZ branch of EclGenericWriter::computeTrans_() in
    // opm/simulators/flow/EclGenericWriter_impl.hpp for the level-zero grid of a serial run;
    // keep the two in step. The writer's rule, per connection between two grid cells:
    //   - only intersections with a neighbour on the same grid level, each pair once (c1 < c2);
    //   - connections touching a numerical aquifer cell are skipped (they are NNCs on output);
    //   - with Cartesian indices min < max: max - min == 1 (nx > 1) is TRANX and
    //     max - min == nx (ny > 1) is TRANY, both skipped here; max - min == nx*ny, or the same
    //     (i, j) with only inactive Cartesian cells between them (directVerticalNeighbors), is
    //     the Z connection, stored at the cell with the smaller Cartesian index (the upper
    //     cell). Every other active cell stays 0 (bottom layer, no active cell below, fault or
    //     other non-neighbour connections, which the writer exports as NNCs instead).
    // The transmissibility is the simulator's own for the pair: in serial runs the writer's
    // globalTrans() is this same problem().eclTransmissibilities() object (FlowProblemBlackoil::
    // finishInit), which stays populated for the whole run (only the vanguard's global copy is
    // released). Values are converted from SI to the deck unit system with
    // UnitSystem::measure::transmissibility, as the output layer does for INIT, so the array is
    // directly comparable with INIT TRANZ (which is single precision on file).
    static py::array_t<double> getStaticTranzArray(Base& self)
    {
        requireInitialized(self, "TRANZ");
        requireSerial(self, "TRANZ");

        const auto& simulator = *self.simulator_;
        const auto& grid_view = simulator.gridView();
        const auto& elem_mapper = simulator.model().elementMapper();
        const auto& trans = simulator.problem().eclTransmissibilities();
        const auto& ecl_state = simulator.vanguard().eclState();
        const auto& units = ecl_state.getUnits();
        const auto& input_grid = ecl_state.getInputGrid();
        const std::size_t nx = input_grid.getNX();
        const std::size_t ny = input_grid.getNY();

        // Element-mapper index == live dof index == position in active_to_global (the face-rate
        // and NNC code above rely on the same identity); entries are Cartesian indices
        // i + nx*(j + ny*k), increasing with the dof index.
        const auto& active_to_global = activeToGlobalCellVector(self);
        const auto& cartesian_active = self.live_reservoir_data_cache_.cartesian_active;

        // Sorted Cartesian ids of numerical aquifer cells (the writer's isNumAquCell_()).
        const auto num_aqu_cells = ecl_state.aquifer().hasNumericalAquifer()
            ? ecl_state.aquifer().numericalAquifers().allAquiferCellIds()
            : std::vector<std::size_t>{};
        const auto is_num_aqu_cell = [&num_aqu_cells](const std::size_t cart_idx) {
            return std::binary_search(num_aqu_cells.begin(), num_aqu_cells.end(), cart_idx);
        };

        std::vector<double> tranz(simulator.model().numGridDof(), 0.0);
        for (const auto& elem : elements(grid_view)) {
            for (const auto& is : intersections(grid_view, elem)) {
                if (!is.neighbor()) {
                    continue; // domain boundary
                }
                if (is.inside().level() != is.outside().level()) {
                    continue; // the writer treats cross-level connections as NNCs
                }
                const auto c1 = static_cast<unsigned>(elem_mapper.index(is.inside()));
                const auto c2 = static_cast<unsigned>(elem_mapper.index(is.outside()));
                if (c1 > c2) {
                    continue; // each connection once, as the writer does
                }
                const auto cart1 = static_cast<std::size_t>(active_to_global[c1]);
                const auto cart2 = static_cast<std::size_t>(active_to_global[c2]);
                if (is_num_aqu_cell(cart1) || is_num_aqu_cell(cart2)) {
                    continue; // numerical aquifer connections are NNCs on output
                }
                const auto min_cart = std::min(cart1, cart2);
                const auto max_cart = std::max(cart1, cart2);
                if (max_cart - min_cart == 1 && nx > 1) {
                    continue; // TRANX connection
                }
                if (max_cart - min_cart == nx && ny > 1) {
                    continue; // TRANY connection
                }
                if (max_cart - min_cart == nx * ny ||
                    LiveReservoirDataDetail::directVerticalNeighbors(
                        nx, ny, cartesian_active, min_cart, max_cart)) {
                    // TRANZ belongs to the upper cell (smaller Cartesian index, smaller k).
                    const auto upper_dof = (cart1 == min_cart) ? c1 : c2;
                    tranz[upper_dof] = units.from_si(UnitSystem::measure::transmissibility,
                                                     trans.transmissibility(c1, c2));
                }
            }
        }
        return LiveReservoirDataDetail::copyToArray(tranz);
    }

    static constexpr bool enableMech = getPropValue<TypeTag, Properties::EnableMech>();

    // TPSA geomechanics arrays of the current state, one per requested name, in one pass over
    // the cells. Instantiated only for a class built with EnableMech: every call sits inside
    // `if constexpr (enableMech)`, the guard OutputBlackoilModule uses for the same model.
    //
    // The values are the ones OPM writes to the restart file under the same names
    // (OutputBlackoilModule::setupExtractors_, MechContainer and TpsaContainer::outputRestart):
    //   - STRESS*: TpsaModel::stress(cell), the stress tensor of the cell as a least-squares
    //     fit to the traction of its faces (opm/models/tpsa/tpsamodel.hpp). The face tractions
    //     are refreshed in FlowProblemTPSA::endTimeStep(), so the tensor is that of the last
    //     converged timestep and zero before the first. Faces with a non-neighbour connection
    //     are left out of the fit (TPSA does not handle NNCs), so the tensor of a cell next to
    //     a fault or another NNC is not reliable. The tensor is fitted once per cell for all
    //     requested components. Sign as OPM writes it; TPSA has no initial stress, so the
    //     values are changes since the start of the run.
    //   - DISPX/Y/Z: TpsaModel::disp(cell), the displacement of the cell centre since the
    //     start of the run.
    //   - SPRES: TpsaModel::solidPressure(cell), TPSA's solid pressure.
    // Stress and solid pressure use UnitSystem::measure::pressure, displacement
    // UnitSystem::measure::length, as in the restart output, and are converted from SI to the
    // deck unit system (bar and m for METRIC), as TRANZ above, so a name means the same live
    // and in a restart file. Cell order: the dof index, as every other live cell array (TPSA
    // uses the flow model's cell index, as the output module does).
    static py::dict getTpsaArrays(Base& self, const std::vector<std::string>& names)
    {
        using LiveReservoirDataDetail::TpsaArray;
        using LiveReservoirDataDetail::TpsaArrayKind;

        const auto& simulator = *self.simulator_;
        const auto& model = simulator.problem().geoMechModel();
        const auto& units = simulator.vanguard().eclState().getUnits();
        const auto num_dof = static_cast<unsigned>(simulator.model().numGridDof());

        std::vector<const TpsaArray*> arrays;
        arrays.reserve(names.size());
        bool need_stress = false;
        for (const auto& name : names) {
            arrays.push_back(LiveReservoirDataDetail::findTpsaArray(name));
            need_stress = need_stress || arrays.back()->kind == TpsaArrayKind::Stress;
        }

        std::vector<std::vector<double>> values(arrays.size(), std::vector<double>(num_dof, 0.0));
        using StressTensor = decltype(model.stress(0u, true));
        for (unsigned cell = 0; cell < num_dof; ++cell) {
            const auto stress = need_stress ? model.stress(cell, /*with_fracture*/true) : StressTensor{};
            for (std::size_t index = 0; index < arrays.size(); ++index) {
                const auto& array = *arrays[index];
                switch (array.kind) {
                case TpsaArrayKind::Stress:
                    values[index][cell] = units.from_si(UnitSystem::measure::pressure,
                                                        stress[array.voigt]);
                    break;
                case TpsaArrayKind::Displacement:
                    values[index][cell] = units.from_si(UnitSystem::measure::length,
                                                        model.disp(cell, true)[array.component]);
                    break;
                case TpsaArrayKind::SolidPressure:
                    values[index][cell] = units.from_si(UnitSystem::measure::pressure,
                                                        model.solidPressure(cell));
                    break;
                }
            }
        }

        py::dict result;
        for (std::size_t index = 0; index < arrays.size(); ++index) {
            result[py::str(arrays[index]->name)] = LiveReservoirDataDetail::copyToArray(values[index]);
        }
        return result;
    }

    static py::array_t<long long> getActiveToGlobalCells(Base& self)
    {
        requireInitialized(self, "get_active_to_global_cells");
        requireSerial(self, "get_active_to_global_cells");

        const auto& active_to_global = activeToGlobalCellVector(self);
        auto values = LiveReservoirDataDetail::makeArray<long long>(active_to_global.size());
        auto values_mut = values.template mutable_unchecked<1>();
        for (std::size_t active_index = 0; active_index < active_to_global.size(); ++active_index) {
            values_mut(active_index) = static_cast<long long>(active_to_global[active_index]);
        }
        return values;
    }

    static py::tuple availableLiveCellArrays(Base& self)
    {
        requireInitialized(self, "available_live_cell_arrays");
        std::vector<std::string> names{"RPORV", "PRESSURE"};
        if (FluidSystem::phaseIsActive(FluidSystem::waterPhaseIdx)) {
            names.push_back("SWAT");
            names.push_back("1OVERBW");
            if (hasCompletedConvergedTimestep(self)) {
                names.push_back("WATER_RESERVOIR_FACE_RATE_I+");
                names.push_back("WATER_RESERVOIR_FACE_RATE_J+");
                names.push_back("WATER_RESERVOIR_FACE_RATE_K+");
                names.push_back("WATER_SURFACE_FACE_RATE_I+");
                names.push_back("WATER_SURFACE_FACE_RATE_J+");
                names.push_back("WATER_SURFACE_FACE_RATE_K+");
            }
        }
        if (FluidSystem::phaseIsActive(FluidSystem::gasPhaseIdx)) {
            names.push_back("SGAS");
        }
        if (FluidSystem::phaseIsActive(FluidSystem::oilPhaseIdx)) {
            names.push_back("SOIL");
        }
        names.push_back("TEMP");
        // Static: readable from step_init() on, before any converged timestep.
        names.push_back("TRANZ");
        if constexpr (enableMech) {
            // Readable from step_init() on; zero before the first converged timestep.
            for (const auto& array : LiveReservoirDataDetail::tpsaArrays) {
                names.push_back(array.name);
            }
        }
        return LiveReservoirDataDetail::tupleFromStrings(names);
    }

    static py::array_t<double> getLiveCellArray(Base& self, const std::string& name)
    {
        requireInitialized(self, "get_live_cell_array");
        if (name == "RPORV") {
            return getDynamicPoreVolumeArray(self);
        }
        if (name == "SWAT") {
            if (!FluidSystem::phaseIsActive(FluidSystem::waterPhaseIdx)) {
                LiveReservoirDataDetail::raisePythonError(PyExc_KeyError, "Water phase is inactive.");
            }
            return LiveReservoirDataDetail::copyToArray(
                self.getFluidState().getFluidStateVariable("Sw"));
        }
        if (name == "1OVERBW") {
            return getWaterInverseFormationVolumeFactorArray(self);
        }
        if (name == "TRANZ") {
            return getStaticTranzArray(self);
        }
        if (name == "SGAS") {
            if (!FluidSystem::phaseIsActive(FluidSystem::gasPhaseIdx)) {
                LiveReservoirDataDetail::raisePythonError(PyExc_KeyError, "Gas phase is inactive.");
            }
            return LiveReservoirDataDetail::copyToArray(
                self.getFluidState().getFluidStateVariable("Sg"));
        }
        if (name == "SOIL") {
            if (!FluidSystem::phaseIsActive(FluidSystem::oilPhaseIdx)) {
                LiveReservoirDataDetail::raisePythonError(PyExc_KeyError, "Oil phase is inactive.");
            }
            return LiveReservoirDataDetail::copyToArray(
                self.getFluidState().getFluidStateVariable("So"));
        }
        if (name == "TEMP") {
            return LiveReservoirDataDetail::copyToArray(
                self.getFluidState().getFluidStateVariable("T"));
        }
        if (name == "PRESSURE") {
            if (FluidSystem::phaseIsActive(FluidSystem::oilPhaseIdx)) {
                return LiveReservoirDataDetail::copyToArray(
                    self.getFluidState().getFluidStateVariable("po"));
            }
            if (FluidSystem::phaseIsActive(FluidSystem::waterPhaseIdx)) {
                return LiveReservoirDataDetail::copyToArray(
                    self.getFluidState().getFluidStateVariable("pw"));
            }
            if (FluidSystem::phaseIsActive(FluidSystem::gasPhaseIdx)) {
                return LiveReservoirDataDetail::copyToArray(
                    self.getFluidState().getFluidStateVariable("pg"));
            }
        }
        if (isWaterReservoirFaceRateName(name)) {
            const auto arrays = getWaterReservoirFaceRateArrays(
                self,
                name == "WATER_RESERVOIR_FACE_RATE_I+",
                name == "WATER_RESERVOIR_FACE_RATE_J+",
                name == "WATER_RESERVOIR_FACE_RATE_K+");
            return arrays[py::str(name)].template cast<py::array_t<double>>();
        }
        if (isWaterSurfaceFaceRateName(name)) {
            const auto arrays = getWaterSurfaceFaceRateArrays(
                self,
                name == "WATER_SURFACE_FACE_RATE_I+",
                name == "WATER_SURFACE_FACE_RATE_J+",
                name == "WATER_SURFACE_FACE_RATE_K+");
            return arrays[py::str(name)].template cast<py::array_t<double>>();
        }
        if constexpr (enableMech) {
            if (LiveReservoirDataDetail::findTpsaArray(name) != nullptr) {
                const auto arrays = getTpsaArrays(self, {name});
                return arrays[py::str(name)].template cast<py::array_t<double>>();
            }
        }
        LiveReservoirDataDetail::raisePythonError(
            PyExc_KeyError,
            "Unknown live cell array: " + name);
        return {};
    }

    static py::dict getLiveCellArrays(Base& self, const std::vector<std::string>& names)
    {
        py::dict result;
        bool want_res_i = false;
        bool want_res_j = false;
        bool want_res_k = false;
        bool want_surf_i = false;
        bool want_surf_j = false;
        bool want_surf_k = false;
        // TPSA arrays are collected and read in one pass, so the stress tensor of each cell is
        // fitted once for all requested components. Stays empty without EnableMech, where a
        // TPSA name falls through to getLiveCellArray and its unknown-array KeyError.
        std::vector<std::string> tpsa_names;
        for (const auto& name : names) {
            if constexpr (enableMech) {
                if (LiveReservoirDataDetail::findTpsaArray(name) != nullptr) {
                    tpsa_names.push_back(name);
                    continue;
                }
            }
            if (name == "WATER_RESERVOIR_FACE_RATE_I+") {
                want_res_i = true;
            }
            else if (name == "WATER_RESERVOIR_FACE_RATE_J+") {
                want_res_j = true;
            }
            else if (name == "WATER_RESERVOIR_FACE_RATE_K+") {
                want_res_k = true;
            }
            else if (name == "WATER_SURFACE_FACE_RATE_I+") {
                want_surf_i = true;
            }
            else if (name == "WATER_SURFACE_FACE_RATE_J+") {
                want_surf_j = true;
            }
            else if (name == "WATER_SURFACE_FACE_RATE_K+") {
                want_surf_k = true;
            }
            else {
                result[py::str(name)] = getLiveCellArray(self, name);
            }
        }
        if (want_res_i || want_res_j || want_res_k) {
            const auto arrays = getWaterReservoirFaceRateArrays(self, want_res_i, want_res_j, want_res_k);
            if (want_res_i) {
                result["WATER_RESERVOIR_FACE_RATE_I+"] = arrays["WATER_RESERVOIR_FACE_RATE_I+"];
            }
            if (want_res_j) {
                result["WATER_RESERVOIR_FACE_RATE_J+"] = arrays["WATER_RESERVOIR_FACE_RATE_J+"];
            }
            if (want_res_k) {
                result["WATER_RESERVOIR_FACE_RATE_K+"] = arrays["WATER_RESERVOIR_FACE_RATE_K+"];
            }
        }
        if (want_surf_i || want_surf_j || want_surf_k) {
            const auto arrays = getWaterSurfaceFaceRateArrays(self, want_surf_i, want_surf_j, want_surf_k);
            if (want_surf_i) {
                result["WATER_SURFACE_FACE_RATE_I+"] = arrays["WATER_SURFACE_FACE_RATE_I+"];
            }
            if (want_surf_j) {
                result["WATER_SURFACE_FACE_RATE_J+"] = arrays["WATER_SURFACE_FACE_RATE_J+"];
            }
            if (want_surf_k) {
                result["WATER_SURFACE_FACE_RATE_K+"] = arrays["WATER_SURFACE_FACE_RATE_K+"];
            }
        }
        if constexpr (enableMech) {
            if (!tpsa_names.empty()) {
                requireInitialized(self, "get_live_cell_arrays");
                for (const auto item : getTpsaArrays(self, tpsa_names)) {
                    result[item.first] = item.second;
                }
            }
        }
        return result;
    }

    static py::dict getLiveWellTopology(Base& self)
    {
        requireInitialized(self, "get_live_well_topology");
        requireSerial(self, "get_live_well_topology");

        const auto& well_model = self.simulator_->problem().wellModel();
        const auto& live_wells = well_model.localNonshutWells();
        const auto& well_state = well_model.wellState();
        const auto num_wells = well_state.size();
        std::size_t num_perfs = 0;
        for (std::size_t well_index = 0; well_index < num_wells; ++well_index) {
            num_perfs += well_state.well(well_index).perf_data.size();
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
            well_names[well_index] = py::cast(well_state.name(well_index));

            decltype(live_wells.front().get()) live_well = nullptr;
            for (const auto& well_ptr : live_wells) {
                if (static_cast<std::size_t>(well_ptr->indexOfWell()) == well_index) {
                    live_well = well_ptr.get();
                    break;
                }
            }

            const auto& perf_data = ws.perf_data;
            auto connxt = LiveReservoirDataDetail::linearCompletionConnxt(perf_data.size());
            if (live_well != nullptr) {
                connxt = LiveReservoirDataDetail::buildCompletionConnxt(
                    well_state.name(well_index), live_well->wellEcl(), perf_data);
            }
            for (std::size_t perf_index = 0; perf_index < perf_data.size(); ++perf_index, ++perf_offset) {
                std::array<int, 3> coords{};
                self.simulator_->vanguard().cartesianCoordinate(perf_data.cell_index[perf_index], coords);
                perf_well_index_mut(perf_offset) = static_cast<long long>(well_index);
                perf_i_mut(perf_offset) = coords[0];
                perf_j_mut(perf_offset) = coords[1];
                perf_k_mut(perf_offset) = coords[2];
                perf_connxt_mut(perf_offset) = connxt[perf_index];
                perf_ecl_index_mut(perf_offset) = static_cast<long long>(perf_data.ecl_index[perf_index]);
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

    static py::dict getLiveWellRates(Base& self)
    {
        requireInitialized(self, "get_live_well_rates");
        requireSerial(self, "get_live_well_rates");
        if (!FluidSystem::phaseIsActive(FluidSystem::waterPhaseIdx)) {
            LiveReservoirDataDetail::raisePythonError(
                PyExc_KeyError, "Live well water-rate export requires an active water phase.");
        }

        const auto& well_model = self.simulator_->problem().wellModel();
        const auto& live_wells = well_model.localNonshutWells();
        const auto& well_state = well_model.wellState();
        const int water_phase_idx = FluidSystem::waterPhaseIdx;
        const int water_active_idx =
            well_state.phaseUsageInfo().canonicalToActivePhaseIdx(water_phase_idx);
        using Scalar = typename FluidSystem::Scalar;

        const auto num_wells = well_state.size();
        std::size_t num_perfs = 0;
        for (std::size_t well_index = 0; well_index < num_wells; ++well_index) {
            num_perfs += well_state.well(well_index).perf_data.size();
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
            well_is_open_mut(well_index) = ws.status == WellStatus::OPEN;
            well_is_injector_mut(well_index) = !ws.producer;
            well_rate_mut(well_index) = -ws.surface_rates[water_active_idx];
            well_reservoir_rate_mut(well_index) = -ws.reservoir_rates[water_active_idx];

            decltype(live_wells.front().get()) live_well = nullptr;
            for (const auto& well_ptr : live_wells) {
                if (static_cast<std::size_t>(well_ptr->indexOfWell()) == well_index) {
                    live_well = well_ptr.get();
                    break;
                }
            }

            const auto& perf_data = ws.perf_data;
            for (std::size_t perf_index = 0; perf_index < perf_data.size(); ++perf_index, ++perf_offset) {
                // A shut well has no live well object, and the well state keeps its last
                // perforation rates for one step after the shut, so the surface rate is zero
                // here as the reservoir rate below is. A stopped well that still crossflows
                // has a live well object and keeps its rates in both bases.
                perf_rate_mut(perf_offset) = live_well == nullptr ? 0.0 :
                    -perf_data.phase_rates[perf_index * well_state.numPhases() + water_active_idx];

                std::vector<Scalar> surface_rates_perf(well_state.numPhases(), 0.0);
                std::vector<Scalar> voidage_rates_perf(well_state.numPhases(), 0.0);
                for (int phase = 0; phase < well_state.numPhases(); ++phase) {
                    surface_rates_perf[phase] =
                        perf_data.phase_rates[perf_index * well_state.numPhases() + phase];
                }
                if (live_well != nullptr) {
                    live_well->rateConverter().calcReservoirVoidageRates(
                        /*fipreg*/ 0,
                        live_well->pvtRegionIdx(),
                        surface_rates_perf,
                        voidage_rates_perf);
                }
                else if (ws.status == WellStatus::OPEN) {
                    throw std::runtime_error(
                        "Cannot compute live reservoir completion rates for open well '" + ws.name + "'.");
                }
                perf_reservoir_rate_mut(perf_offset) = -voidage_rates_perf[water_active_idx];
            }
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

    static py::dict getLiveNncTopology(Base& self)
    {
        requireInitialized(self, "get_live_nnc_topology");
        requireSerial(self, "get_live_nnc_topology");

        const auto& cache = liveNncTopologyCache(self);
        auto nnc1 = LiveReservoirDataDetail::makeArray<long long>(cache.nnc_pairs.size());
        auto nnc2 = LiveReservoirDataDetail::makeArray<long long>(cache.nnc_pairs.size());
        auto nnc1_mut = nnc1.template mutable_unchecked<1>();
        auto nnc2_mut = nnc2.template mutable_unchecked<1>();

        for (std::size_t index = 0; index < cache.nnc_pairs.size(); ++index) {
            nnc1_mut(index) = static_cast<long long>(cache.nnc_pairs[index].first) + 1;
            nnc2_mut(index) = static_cast<long long>(cache.nnc_pairs[index].second) + 1;
        }

        py::dict result;
        result["nnc1"] = nnc1;
        result["nnc2"] = nnc2;
        return result;
    }

    static py::dict getLiveNncRates(Base& self)
    {
        requireInitialized(self, "get_live_nnc_rates");
        requireSerial(self, "get_live_nnc_rates");
        requireCompletedConvergedTimestep(self, "Live NNC reservoir water rates");
        if (!FluidSystem::phaseIsActive(FluidSystem::waterPhaseIdx)) {
            LiveReservoirDataDetail::raisePythonError(
                PyExc_KeyError, "Live NNC water-rate export requires an active water phase.");
        }

        const auto& cache = ensureWaterFluxCache(self);
        py::dict result;
        result["water_reservoir_rate"] =
            LiveReservoirDataDetail::copyToArray(cache.nnc_water_reservoir_rate);
        result["water_surface_rate"] =
            LiveReservoirDataDetail::copyToArray(cache.nnc_water_surface_rate);
        return result;
    }

};

template<class TypeTag, class PyClass>
void bindLiveReservoirData(PyClass& cls)
{
    using Data = PyLiveReservoirData<TypeTag>;
    cls.def("get_active_to_global_cells", &Data::getActiveToGlobalCells,
            "Return zero-based global Cartesian cell indices for active live arrays.")
        .def("available_live_cell_arrays", &Data::availableLiveCellArrays,
             "Return names of cell arrays available from the current live simulator state.")
        .def("get_live_cell_array", &Data::getLiveCellArray, py::arg("name"),
             "Return one live cell array by name; RPORV uses dynamic porosity. TRANZ is the "
             "static Z transmissibility of each active cell to the cell below (INIT TRANZ rule, "
             "deck units, serial runs only), readable right after step_init(). A class built "
             "with geomechanics (BlackOilTpsaSimulator) also offers the TPSA arrays STRESSXX, "
             "STRESSYY, STRESSZZ, STRESSYZ, STRESSXZ, STRESSXY, DISPX, DISPY, DISPZ and SPRES "
             "(restart names and deck units; changes since the start of the run).")
        .def("get_live_cell_arrays", &Data::getLiveCellArrays, py::arg("names"),
             "Return several live cell arrays by name.")
        .def("get_live_well_topology", &Data::getLiveWellTopology,
             "Return fixed live well and perforation topology.")
        .def("get_live_well_rates", &Data::getLiveWellRates,
             "Return current live well reservoir and surface-equivalent water rates.")
        .def("get_live_nnc_topology", &Data::getLiveNncTopology,
             "Return fixed live NNC topology.")
        .def("get_live_nnc_rates", &Data::getLiveNncRates,
             "Return current live NNC reservoir and surface-equivalent water rates.");
}

} // namespace Opm::Pybind

#endif // OPM_PY_LIVE_RESERVOIR_DATA_IMPL_HEADER_INCLUDED
