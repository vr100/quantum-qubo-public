DEFAULT_ERROR_CODE = -1

"""Raised when there is any failure while solving the qubo."""
class QuboError(Exception):

  def __init__(self, message, error_code=DEFAULT_ERROR_CODE):
    super().__init__(message)
    self.error_code = error_code

  def get_error_code(self):
    return self.error_code
