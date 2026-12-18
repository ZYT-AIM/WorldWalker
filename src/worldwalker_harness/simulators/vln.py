"""Habitat 环境和 VLN-CE 路径指标。"""
from pathlib import Path

from worldwalker_harness.paths import VLN_DATA


def register_measures():
    from habitat.core.embodied_task import Measure
    from habitat.core.registry import registry

    class RouteMeasure(Measure):
        def _get_uuid(self, *args, **kwargs):
            return self.cls_uuid

        def reset_metric(self, *args, task, **kwargs):
            task.measurements.check_measure_dependencies(self.uuid, ["distance_to_goal"])
            self._metric = self.initial
            self.update_metric(task=task)

        def update_metric(self, *args, task, **kwargs):
            distance = task.measurements.measures["distance_to_goal"].get_metric()
            self._metric = self.accumulate(float(distance))

    class RouteMinDistance(RouteMeasure):
        cls_uuid = "oracle_navigation_error"
        initial = float("inf")

        def accumulate(self, distance):
            return min(self._metric, distance)

    class RouteReached(RouteMeasure):
        cls_uuid = "oracle_success"
        initial = 0.0

        def __init__(self, *args, config, **kwargs):
            super().__init__(*args, **kwargs)
            self.radius = config.success_distance

        def accumulate(self, distance):
            return float(self._metric or distance < self.radius)

    for measure in (RouteReached, RouteMinDistance):
        if registry.get_measure(measure.__name__) is None:
            registry.register_measure(measure)


def make_env(config_path, split):
    import habitat
    from habitat.config.default_structured_configs import (
        CollisionsMeasurementConfig,
        TopDownMapMeasurementConfig,
        SuccessMeasurementConfig,
    )
    from worldwalker_harness.simulators.habitat_topdown import register as register_map

    register_measures()
    register_map()
    config = habitat.get_config(str(Path(config_path).resolve()))
    with habitat.config.read_write(config):
        dataset = config.habitat.dataset
        dataset.split = split
        dataset.data_path = str(VLN_DATA / dataset.data_path)
        dataset.scenes_dir = str(VLN_DATA / dataset.scenes_dir)
        metrics = config.habitat.task.measurements
        metrics.oracle_success = SuccessMeasurementConfig(
            type="RouteReached", success_distance=metrics.success.success_distance
        )
        metrics.top_down_map = TopDownMapMeasurementConfig(
            type="FloorTopDownMap", draw_shortest_path=False, draw_goal_positions=False,
            draw_view_points=False, draw_goal_aabbs=False,
        )
        metrics.collisions = CollisionsMeasurementConfig()
    return habitat.Env(config=config)
