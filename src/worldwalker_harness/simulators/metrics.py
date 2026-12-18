import math


def navigation_success(metrics):
    value = metrics.get("success")
    return value is not None and math.isfinite(float(value)) and bool(value)
