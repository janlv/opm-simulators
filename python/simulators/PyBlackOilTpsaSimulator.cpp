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

// BlackOilTpsaSimulator: the black-oil simulator with TPSA geomechanics (deck keywords MECH and
// MECHSOLV TPSA). The stress model is fixed at compile time by the type tag, so this is a class
// of its own: BlackOilSimulator uses FlowProblemTPFA, where EnableMech is false. The type tag
// below is the one flow dispatches such a deck to, FlowBlackOilProblemTPSA of
// flow/flow_blackoil_tpsa.cpp; keep the two in step. That file is compiled only into the flow
// executables (object library flow_libblackoil_tpsa), never into this module, so the tag is
// defined once per binary. The methods, their docstrings and the live reservoir data API are
// those of BlackOilSimulator; the live API adds the TPSA arrays (STRESS*, DISP*, SPRES) for
// this class only (PyLiveReservoirData_impl.hpp).

#include "config.h"

#include <opm/models/blackoil/blackoilconvectivemixingmodule.hh>
#include <opm/models/blackoil/blackoildiffusionmodule.hh>
#include <opm/models/blackoil/blackoillocalresidualtpfa.hh>

#include <opm/models/discretization/common/tpfalinearizer.hh>

#include <opm/simulators/flow/BlackoilModelProperties.hpp>
#include <opm/simulators/flow/TTagFlowProblemTPSA.hpp>
#include <opm/simulators/flow/python/PyBaseSimulator.hpp>
#include <opm/simulators/flow/python/PyLiveReservoirData.hpp>
#include <opm/simulators/flow/python/PyTimeStepping.hpp>
// NOTE: This file will be generated at compile time and placed in the build directory
// See python/generate_docstring_hpp.py, and python/simulators/CMakeLists.txt for details.
// The black-oil docstrings are reused: the methods are the same.
#include <PyBlackOilSimulatorDoc.hpp>
// NOTE: EXIT_SUCCESS, EXIT_FAILURE is defined in cstdlib
#include <cstdlib>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

namespace Opm::Properties {

namespace TTag {

struct FlowBlackOilProblemTPSA
{ using InheritsFrom = std::tuple<FlowProblem, FlowProblemTpsa>; };

}  // namespace Opm::Properties::TTag

// ///
// Flow related properties
// ///
template<class TypeTag>
struct Linearizer<TypeTag, TTag::FlowBlackOilProblemTPSA>
{ using type = TpfaLinearizer<TypeTag>; };

template<class TypeTag>
struct LocalResidual<TypeTag, TTag::FlowBlackOilProblemTPSA>
{ using type = BlackOilLocalResidualTPFA<TypeTag>; };

template<class TypeTag>
struct EnableDiffusion<TypeTag, TTag::FlowBlackOilProblemTPSA>
{ static constexpr bool value = false; };

template<class TypeTag>
struct AvoidElementContext<TypeTag, TTag::FlowBlackOilProblemTPSA>
{ static constexpr bool value = true; };

// ///
// TPSA related properties
// ///
template <class TypeTag>
struct EnableMech<TypeTag, TTag::FlowBlackOilProblemTPSA>
{ static constexpr bool value = true; };

template <class TypeTag>
struct Problem<TypeTag, TTag::FlowBlackOilProblemTPSA>
{ using type = FlowProblemTPSA<TypeTag>; };

template <class TypeTag>
struct NonlinearSystem<TypeTag, TTag::FlowBlackOilProblemTPSA>
{ using type = NonlinearSystemBlackOilReservoirTPSA<TypeTag>; };

}  // namespace Opm::Properties

namespace Opm::Pybind {

class PyBlackOilTpsaSimulator : public PyBaseSimulator<Opm::Properties::TTag::FlowBlackOilProblemTPSA>
{
private:
    using BaseType = PyBaseSimulator<Opm::Properties::TTag::FlowBlackOilProblemTPSA>;

public:
    PyBlackOilTpsaSimulator(const std::string& deck_filename,
                            const std::vector<std::string>& args)
        : BaseType(deck_filename, args)
    {}

    PyBlackOilTpsaSimulator(std::shared_ptr<Opm::Deck> deck,
                            std::shared_ptr<Opm::EclipseState> state,
                            std::shared_ptr<Opm::Schedule> schedule,
                            std::shared_ptr<Opm::SummaryConfig> summary_config,
                            const std::vector<std::string>& args)
        : BaseType(deck, state, schedule, summary_config, args)
    {}
};

// NOTE: We need the below explicit instantiations or else the symbols
//       will not be available in the shared library and we will get
//       undefined symbol errors when trying to import the module in Python.
template class PyBaseSimulator<Opm::Properties::TTag::FlowBlackOilProblemTPSA>;

} // namespace Opm::Pybind

namespace Opm {

template class PyMain<Opm::Properties::TTag::FlowBlackOilProblemTPSA>;
template std::unique_ptr<FlowMain<Opm::Properties::TTag::FlowBlackOilProblemTPSA>>
flowMainInit<Opm::Properties::TTag::FlowBlackOilProblemTPSA>(
    int argc, char** argv, bool outputCout, bool outputFiles);

}  // namespace Opm

namespace py = pybind11;

namespace Opm::Pybind {

void export_PyBlackOilTpsaSimulator(py::module& m)
{
    using namespace Opm::Pybind::DocStrings;
    using TypeTag = Opm::Properties::TTag::FlowBlackOilProblemTPSA;
    py::class_<PyBaseSimulator<TypeTag>>(
        m,
        "_BaseSimulatorBOTpsa",
        py::module_local()
    );
    auto cls = py::class_<PyBlackOilTpsaSimulator, PyBaseSimulator<TypeTag> >(m, "BlackOilTpsaSimulator")
        .def(py::init<const std::string&,
                      const std::vector<std::string>&>(),
             PyBlackOilSimulator_filename_constructor_docstring,
             py::arg("filename"), py::arg("args") = std::vector<std::string>{})
        .def(py::init<
             std::shared_ptr<Opm::Deck>,
             std::shared_ptr<Opm::EclipseState>,
             std::shared_ptr<Opm::Schedule>,
             std::shared_ptr<Opm::SummaryConfig>,
             const std::vector<std::string>&>(),
             PyBlackOilSimulator_objects_constructor_docstring,
             py::arg("Deck"), py::arg("EclipseState"), py::arg("Schedule"), py::arg("SummaryConfig"),
             py::arg("args") = std::vector<std::string>{})
        .def("advance", &PyBaseSimulator<TypeTag>::advance, advance_docstring, py::arg("report_step"))
        .def("check_simulation_finished", &PyBaseSimulator<TypeTag>::checkSimulationFinished,
             checkSimulationFinished_docstring)
        .def("current_step", &PyBaseSimulator<TypeTag>::currentStep, currentStep_docstring)
        .def("get_cell_volumes", &PyBaseSimulator<TypeTag>::getCellVolumes, getCellVolumes_docstring)
        .def("get_dt", &PyBaseSimulator<TypeTag>::getDT, getDT_docstring)
        .def("get_fluidstate_variable", &PyBaseSimulator<TypeTag>::getFluidStateVariable,
            py::return_value_policy::copy, getFluidStateVariable_docstring, py::arg("name"))
        .def("get_porosity", &PyBaseSimulator<TypeTag>::getPorosity, getPorosity_docstring)
        .def("get_primary_variable_meaning", &PyBaseSimulator<TypeTag>::getPrimaryVarMeaning,
            py::return_value_policy::copy, getPrimaryVarMeaning_docstring, py::arg("variable"))
        .def("get_primary_variable_meaning_map", &PyBaseSimulator<TypeTag>::getPrimaryVarMeaningMap,
            py::return_value_policy::copy, getPrimaryVarMeaningMap_docstring, py::arg("variable"))
        .def("get_primary_variable", &PyBaseSimulator<TypeTag>::getPrimaryVariable,
            py::return_value_policy::copy, getPrimaryVariable_docstring, py::arg("variable"))
        .def("run", &PyBaseSimulator<TypeTag>::run, run_docstring)
        .def("set_porosity", &PyBaseSimulator<TypeTag>::setPorosity, setPorosity_docstring, py::arg("array"))
        .def("set_primary_variable", &PyBaseSimulator<TypeTag>::setPrimaryVariable,
            py::arg("variable"), setPrimaryVariable_docstring, py::arg("value"))
        .def("setup_mpi", &PyBaseSimulator<TypeTag>::setupMpi, setupMpi_docstring, py::arg("init"), py::arg("finalize"))
        .def("step", &PyBaseSimulator<TypeTag>::step, step_docstring)
        .def("step_cleanup", &PyBaseSimulator<TypeTag>::stepCleanup, stepCleanup_docstring)
        .def("step_init", &PyBaseSimulator<TypeTag>::stepInit, stepInit_docstring);
    bindTimeStepping<TypeTag>(cls);
    bindLiveReservoirData<TypeTag>(cls);
}

PYBIND11_MODULE(BlackOilTpsa, m)
{
    export_PyBlackOilTpsaSimulator(m);
}

} // namespace Opm::Pybind
