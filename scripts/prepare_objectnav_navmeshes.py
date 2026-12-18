#!/usr/bin/env python3
"""Build and verify navigation meshes for local scenes using the official agent parameters."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path


def prepare(item):
    import habitat_sim as hs
    asset, profile = item
    asset = Path(asset)
    output = asset.with_suffix('.' + profile.get('navmesh_suffix', profile['body']) + '.navmesh')
    config = hs.SimulatorConfiguration()
    config.scene_id = str(asset);config.create_renderer = False;config.enable_physics = False
    agent = hs.agent.AgentConfiguration();agent.sensor_specifications = []
    agent.height = profile['agent']['height_m'];agent.radius = profile['agent']['radius_m']
    sim = hs.Simulator(hs.Configuration(config, [agent]))
    try:
        settings = hs.NavMeshSettings();settings.set_defaults()
        settings.agent_height = agent.height;settings.agent_radius = agent.radius
        if 'max_climb_m' in profile['agent']:settings.agent_max_climb=profile['agent']['max_climb_m']
        if 'cell_height_m' in profile['agent']:settings.cell_height=profile['agent']['cell_height_m']
        if not sim.recompute_navmesh(sim.pathfinder, settings):
            raise ValueError('cannot build official body navmesh: ' + str(asset))
        sim.pathfinder.save_nav_mesh(str(output))
        check = hs.PathFinder()
        if not check.load_nav_mesh(str(output)) or check.navigable_area <= 0:
            raise ValueError('invalid generated navmesh: ' + str(output))
        result = dict(path=str(output),agent=profile['agent'],area_m2=check.navigable_area,
                      sha256=hashlib.file_digest(output.open('rb'),'sha256').hexdigest(),
                      scene=str(asset),include_static_objects=False)
        output.with_suffix(output.suffix+'.json').write_text(json.dumps(result,indent=2)+'\n')
        return result
    finally:
        sim.close()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--catalog',required=True,type=Path)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--dataset', help='Build meshes only for the specified dataset')
    args = parser.parse_args()
    catalog = json.loads(args.catalog.read_text());items = {};missing = set()
    if args.dataset and args.dataset not in catalog['datasets']:
        parser.error('unknown dataset: ' + args.dataset)
    for dataset, spec in catalog['datasets'].items():
        if args.dataset and dataset != args.dataset:
            continue
        for split in spec['splits'].values():
            for shard in split['shards']:
                for scene in shard['scenes']:
                    asset = Path(catalog['scene_root'])/scene
                    if asset.is_file():items[(str(asset),spec['profile'].get('navmesh_suffix', spec['profile']['body']))]=(str(asset),spec['profile'])
                    else:missing.add(str(asset))
    results = []
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        for result in pool.map(prepare,items.values()):
            results.append(result)
            print('navmesh',len(results),'/',len(items),result['path'],flush=True)
    report = dict(prepared=len(results),missing_meshes=sorted(missing),navmeshes=results)
    args.catalog.with_name('navmesh-report.json' if args.catalog.name == 'catalog.json'
                           else args.catalog.stem + '-navmesh-report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
