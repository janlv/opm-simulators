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
#ifndef OPM_PY_COMPOSITIONAL_SIMULATOR_HEADER_INCLUDED
#define OPM_PY_COMPOSITIONAL_SIMULATOR_HEADER_INCLUDED

// The type tag of flow_comp and its properties (linearizer, local residual, well model, flux
// module), unchanged, so that the Python class runs the simulation the flow_comp binary runs.
#include <flowexperimental/comp/flow_comp.hpp>

#include <opm/simulators/flow/python/PyBaseSimulator.hpp>
#include <opm/simulators/flow/python/PyLiveCompositionalWells.hpp>
#include <opm/simulators/flow/python/PyLiveReservoirData.hpp>

#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace Opm::Pybind {

// flow_comp on a deck with NumComp components (COMPS) and water, the type tag flow_comp
// dispatches to for that deck (dispatchFlowComp<NumComp, true>). Decks without water have no
// class: pyFlow transports in the water phase.
template<int NumComp>
class PyCompositionalSimulator
    : public PyBaseSimulator<Opm::Properties::TTag::FlowCompProblem<NumComp, true>>
{
private:
    using TypeTag = Opm::Properties::TTag::FlowCompProblem<NumComp, true>;
    using BaseType = PyBaseSimulator<TypeTag>;

public:
    PyCompositionalSimulator(const std::string& deck_filename,
                             const std::vector<std::string>& args)
        : BaseType(deck_filename, args)
    {}

    PyCompositionalSimulator(std::shared_ptr<Opm::Deck> deck,
                             std::shared_ptr<Opm::EclipseState> state,
                             std::shared_ptr<Opm::Schedule> schedule,
                             std::shared_ptr<Opm::SummaryConfig> summary_config,
                             const std::vector<std::string>& args)
        : BaseType(deck, state, schedule, summary_config, args)
    {}
};

template<int NumComp>
struct PyLiveCompositional<Opm::Properties::TTag::FlowCompProblem<NumComp, true>> : std::true_type {};

} // namespace Opm::Pybind

#endif // OPM_PY_COMPOSITIONAL_SIMULATOR_HEADER_INCLUDED
