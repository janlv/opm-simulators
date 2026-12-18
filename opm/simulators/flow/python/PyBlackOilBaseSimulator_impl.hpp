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
#ifndef OPM_PY_BLACKOIL_BASE_SIMULATOR_IMPL_HEADER_INCLUDED
#define OPM_PY_BLACKOIL_BASE_SIMULATOR_IMPL_HEADER_INCLUDED

// Improve IDE experience
#ifndef OPM_PY_BLACKOIL_BASE_SIMULATOR_HEADER_INCLUDED
#include <config.h>
#include <opm/simulators/flow/python/PyBlackOilBaseSimulator.hpp>
#endif

#include <stdexcept>

namespace py = pybind11;

namespace Opm::Pybind {

template<class TypeTag>
py::array_t<double>
PyBlackOilBaseSimulator<TypeTag>::
getFluidStateVariable(const std::string& name) const
{
    auto vector = getFluidState().getFluidStateVariable(name);
    return py::array(vector.size(), vector.data());
}

template<class TypeTag>
py::array_t<double>
PyBlackOilBaseSimulator<TypeTag>::
getPrimaryVariable(const std::string& variable) const
{
    auto vector = getFluidState().getPrimaryVariable(variable);
    return py::array(vector.size(), vector.data());
}

template<class TypeTag>
py::array_t<int>
PyBlackOilBaseSimulator<TypeTag>::
getPrimaryVarMeaning(const std::string& variable) const
{
    auto vector = getFluidState().getPrimaryVarMeaning(variable);
    return py::array(vector.size(), vector.data());
}

template<class TypeTag>
std::map<std::string, int>
PyBlackOilBaseSimulator<TypeTag>::
getPrimaryVarMeaningMap(const std::string& variable) const
{
    return getFluidState().getPrimaryVarMeaningMap(variable);
}

template<class TypeTag>
void
PyBlackOilBaseSimulator<TypeTag>::
setPrimaryVariable(const std::string& variable,
                   PyCArray array)
{
    std::size_t size_ = array.size();
    const double *data = array.data();
    getFluidState().setPrimaryVariable(variable, data, size_);
}

// PyFluidState holds only the simulator pointer, so it is made per call. The pointer is set by
// step_init() and kept after step_cleanup(), as the fluid state object was before.
template<class TypeTag>
PyFluidState<TypeTag>
PyBlackOilBaseSimulator<TypeTag>::getFluidState() const
{
    if (this->simulator_ == nullptr) {
        throw std::runtime_error(
            "BlackOilSimulator not initialized: "
            "Cannot get reference to fluid state object"
        );
    }
    return PyFluidState<TypeTag>(this->simulator_);
}

}  // namespace Opm::Pybind

#endif // OPM_PY_BLACKOIL_BASE_SIMULATOR_IMPL_HEADER_INCLUDED
