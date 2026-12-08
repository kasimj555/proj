class _M:
    def __init__(self, **kw): self.__dict__.update(kw)
class VehicleLocalPosition(_M): pass
class VehicleAttitude(_M): pass
class VehicleStatus(_M):
    ARMING_STATE_ARMED = 2
    NAVIGATION_STATE_OFFBOARD = 14
class OffboardControlMode(_M): pass
class TrajectorySetpoint(_M): pass
class VehicleCommand(_M):
    VEHICLE_CMD_DO_SET_MODE = 176
    VEHICLE_CMD_COMPONENT_ARM_DISARM = 400
    VEHICLE_CMD_NAV_LAND = 21
