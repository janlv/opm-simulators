# Instead of having the pybind11 extension module, e.g.
#   simulators.cpython-310-x86_64-linux-gnu.so  located
#   directly in the opm directory, we create a package (sub
#   directory) with the same name and place it there.
#   In this way we can do (if needed in the future)
#
#  from opm.simulators import BlackOilSimulator, FoamSimulator, PurePythonUtils, ...
#
#  where FoamSimulator and PurePythonUtils does not currently exists,
#  but could be possible future extensions..
#
from .BlackOil import BlackOilSimulator
from .GasWater import GasWaterSimulator
from .OnePhase import OnePhaseSimulator

# The compositional classes: one extension module Compositional<N> per component count N of
# the build (CMake option OPM_PYTHON_COMPOSITIONAL_COMPONENTS, default "3;5"), each holding the
# class CompositionalSimulator<N> for decks with N components (COMPS) and water. The counts
# are a build choice, so the modules present in this package are the ones imported.
from importlib import import_module as _import_module
from pkgutil import iter_modules as _iter_modules

for _module in _iter_modules(__path__):
    if _module.name.startswith("Compositional"):
        _class_name = "CompositionalSimulator" + _module.name[len("Compositional"):]
        globals()[_class_name] = getattr(
            _import_module("." + _module.name, __name__), _class_name)
del _import_module, _iter_modules
