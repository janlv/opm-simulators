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
#ifndef OPM_PY_LIVE_RESERVOIR_DATA_HEADER_INCLUDED
#define OPM_PY_LIVE_RESERVOIR_DATA_HEADER_INCLUDED

#include <opm/simulators/flow/python/PyBaseSimulator.hpp>

#include <type_traits>

namespace Opm::Pybind {

template<class TypeTag>
struct PyLiveReservoirData;

// True for the compositional (PT-flash) models of flow_comp; specialised in
// PyCompositionalSimulator.hpp. It selects what differs from the black-oil models: the water
// basis of the "SURFACE" names (1/Bw there, water density over its DENSITY reference here) and
// the well model the completion rates are read from (PyLiveCompositionalWells).
template<class TypeTag>
struct PyLiveCompositional : std::false_type {};

// Live well topology and rates of the compositional well model, defined in
// PyLiveCompositionalWells.hpp.
template<class TypeTag>
struct PyLiveCompositionalWells;

template<class TypeTag, class PyClass>
void bindLiveReservoirData(PyClass& cls);

} // namespace Opm::Pybind

#include <opm/simulators/flow/python/PyLiveReservoirData_impl.hpp>

#endif // OPM_PY_LIVE_RESERVOIR_DATA_HEADER_INCLUDED
