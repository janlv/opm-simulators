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
#ifndef OPM_PY_BLACKOIL_BASE_SIMULATOR_HEADER_INCLUDED
#define OPM_PY_BLACKOIL_BASE_SIMULATOR_HEADER_INCLUDED

#include <opm/simulators/flow/python/PyBaseSimulator.hpp>
#include <opm/simulators/flow/python/PyFluidState.hpp>

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace Opm::Pybind {

// The fluid-state and primary-variable methods of the black-oil family (BlackOilSimulator,
// GasWaterSimulator, OnePhaseSimulator). PyFluidState reads the black-oil primary variables
// (pressure, water and composition switches) and the black-oil fluid state (Rs, Rv), so these
// methods live here and not in PyBaseSimulator, which the compositional classes share.
template<class TypeTag>
class PyBlackOilBaseSimulator : public PyBaseSimulator<TypeTag>
{
public:
    using PyBaseSimulator<TypeTag>::PyBaseSimulator;
    using typename PyBaseSimulator<TypeTag>::PyCArray;

    py::array_t<double>
    getFluidStateVariable(const std::string& name) const;

    py::array_t<double> getPrimaryVariable(const std::string& variable) const;
    py::array_t<int> getPrimaryVarMeaning(const std::string& variable) const;

    std::map<std::string, int>
    getPrimaryVarMeaningMap(const std::string& variable) const;

    void setPrimaryVariable(const std::string& idx_name,
                            PyCArray array);

protected:
    // The fluid state of the simulator made by step_init(); throws before it.
    PyFluidState<TypeTag> getFluidState() const;
};

}  // namespace Opm::Pybind

#include <opm/simulators/flow/python/PyBlackOilBaseSimulator_impl.hpp>

#endif  // OPM_PY_BLACKOIL_BASE_SIMULATOR_HEADER_INCLUDED
