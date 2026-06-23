from . import constants
from . import dwave_simulator as dw
from . import qubolite as ql

class DeviceFactory:

  @classmethod
  def get_device(cls, device):
    if device == constants.D_QUBO:
      return ql.QuboliteSimulator()
    return dw.DWaveSimulator()

