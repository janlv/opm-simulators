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
# Black-oil with TPSA geomechanics (deck keywords MECH and MECHSOLV TPSA), the class flow
# itself would choose for such a deck; its live API adds the TPSA stress arrays.
from .BlackOilTpsa import BlackOilTpsaSimulator
from .GasWater import GasWaterSimulator
from .OnePhase import OnePhaseSimulator
