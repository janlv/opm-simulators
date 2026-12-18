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

// One Python module per component count: CMake compiles this file once per entry of
// OPM_PYTHON_COMPOSITIONAL_COMPONENTS, with OPM_PY_COMPOSITIONAL_NUM_COMP set to the count and
// OPM_PY_COMPOSITIONAL_MODULE to the module name (Compositional<N>), as flow_comp compiles one
// dispatch file per count (flowexperimental/comp/flow_comp_dispatch<N>.cpp) to bound the
// compile memory of each translation unit.

#include "config.h"

// As in flow_comp_dispatch<N>.cpp: the generic problem is instantiated here for the
// compositional fluid system.
#include <opm/simulators/flow/FlowGenericProblem_impl.hpp>

#include <opm/simulators/flow/python/PyCompositionalSimulator.hpp>
#include <opm/simulators/flow/python/PyLiveReservoirData.hpp>
#include <opm/simulators/flow/python/PyTimeStepping.hpp>
// NOTE: This file will be generated at compile time and placed in the build directory
// See python/generate_docstring_hpp.py, and python/simulators/CMakeLists.txt for details
#include <PyCompositionalSimulatorDoc.hpp>

#include <cstdlib>
#include <string>

namespace py = pybind11;

namespace {

constexpr int num_comp = OPM_PY_COMPOSITIONAL_NUM_COMP;
using CompTypeTag = Opm::Properties::TTag::FlowCompProblem<num_comp, true>;

} // namespace

// NOTE: We need the below explicit instantiations or else the symbols
//       will not be available in the shared library and we will get
//       undefined symbol errors when trying to import the module in Python.
namespace Opm::Pybind {

template class PyBaseSimulator<CompTypeTag>;

} // namespace Opm::Pybind

namespace Opm {

template class PyMain<CompTypeTag>;
template std::unique_ptr<FlowMain<CompTypeTag>>
flowMainInit<CompTypeTag>(int argc, char** argv, bool outputCout, bool outputFiles);

} // namespace Opm

namespace Opm::Pybind {

void export_PyCompositionalSimulator(py::module& m)
{
    using namespace Opm::Pybind::DocStrings;
    using TypeTag = CompTypeTag;
    using Simulator = PyCompositionalSimulator<num_comp>;
    const std::string class_name = "CompositionalSimulator" + std::to_string(num_comp);
    const std::string base_name = "_BaseSimulatorComp" + std::to_string(num_comp);

    py::class_<PyBaseSimulator<TypeTag>>(
        m,
        base_name.c_str(),
        py::module_local()
    );
    // The methods of BlackOilSimulator without its fluid-state and primary-variable methods,
    // which read black-oil variables (PyBlackOilBaseSimulator).
    auto cls = py::class_<Simulator, PyBaseSimulator<TypeTag>>(m, class_name.c_str(),
                                                              PyCompositionalSimulator_docstring)
        .def(py::init<const std::string&,
                      const std::vector<std::string>&>(),
             PyCompositionalSimulator_filename_constructor_docstring,
             py::arg("filename"), py::arg("args") = std::vector<std::string>{})
        .def(py::init<
             std::shared_ptr<Opm::Deck>,
             std::shared_ptr<Opm::EclipseState>,
             std::shared_ptr<Opm::Schedule>,
             std::shared_ptr<Opm::SummaryConfig>,
             const std::vector<std::string>&>(),
             PyCompositionalSimulator_objects_constructor_docstring,
             py::arg("Deck"), py::arg("EclipseState"), py::arg("Schedule"), py::arg("SummaryConfig"),
             py::arg("args") = std::vector<std::string>{})
        .def("advance", &PyBaseSimulator<TypeTag>::advance, advance_docstring, py::arg("report_step"))
        .def("check_simulation_finished", &PyBaseSimulator<TypeTag>::checkSimulationFinished,
             checkSimulationFinished_docstring)
        .def("current_step", &PyBaseSimulator<TypeTag>::currentStep, currentStep_docstring)
        .def("get_cell_volumes", &PyBaseSimulator<TypeTag>::getCellVolumes, getCellVolumes_docstring)
        .def("get_dt", &PyBaseSimulator<TypeTag>::getDT, getDT_docstring)
        .def("get_porosity", &PyBaseSimulator<TypeTag>::getPorosity, getPorosity_docstring)
        .def("run", &PyBaseSimulator<TypeTag>::run, run_docstring)
        .def("set_porosity", &PyBaseSimulator<TypeTag>::setPorosity, setPorosity_docstring, py::arg("array"))
        .def("setup_mpi", &PyBaseSimulator<TypeTag>::setupMpi, setupMpi_docstring, py::arg("init"), py::arg("finalize"))
        .def("step", &PyBaseSimulator<TypeTag>::step, step_docstring)
        .def("step_cleanup", &PyBaseSimulator<TypeTag>::stepCleanup, stepCleanup_docstring)
        .def("step_init", &PyBaseSimulator<TypeTag>::stepInit, stepInit_docstring);
    bindTimeStepping<TypeTag>(cls);
    bindLiveReservoirData<TypeTag>(cls);
}

PYBIND11_MODULE(OPM_PY_COMPOSITIONAL_MODULE, m)
{
    export_PyCompositionalSimulator(m);
}

} // namespace Opm::Pybind
