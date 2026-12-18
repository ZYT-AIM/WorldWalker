import math


def scalar_metrics(metrics):
    values = {key: value.item() if hasattr(value, 'item') else value
              for key, value in metrics.items()
              if isinstance(value, (int, float, bool)) or getattr(value, 'shape', None) == ()}
    invalid = [key for key, value in values.items() if not math.isfinite(value)]
    return {key: None if key in invalid else value for key, value in values.items()}, invalid


def initial_geometry_error(metrics):
    distance = metrics.get('distance_to_goal')
    return distance is not None and not math.isfinite(float(distance))


def finite_result(result):
    metrics = result.get("metrics")
    if not isinstance(metrics, dict) or not {"success", "spl"}.issubset(metrics):
        return False
    return all(isinstance(value, (int, float)) and math.isfinite(value) for value in metrics.values())
