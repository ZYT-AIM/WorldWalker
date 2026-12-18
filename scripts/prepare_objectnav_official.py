#!/usr/bin/env python3
"""Unpack official annotations, index public splits, and copy scene assets to the configured asset root."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import tarfile
import zipfile

PROFILES = {
    'stretch': dict(body='stretch', navmesh_suffix='stretch-ovon-v2',
                    agent=dict(height_m=1.41,radius_m=.17,max_climb_m=.1,cell_height_m=.05),
                    camera=dict(width=360,height=640,hfov_deg=42.,camera_height_m=1.31),
                    forward_step_m=.25,turn_angle_deg=30.,success_distance_m=.1),
    'stretch2023': dict(body='stretch2023', agent=dict(height_m=1.41,radius_m=.17,max_climb_m=.1,cell_height_m=.05),
                       camera=dict(width=480,height=640,hfov_deg=42.,camera_height_m=1.31),
                       forward_step_m=.25,turn_angle_deg=30.,success_distance_m=.1),
}
LOCK = Path(__file__).resolve().parents[1] / 'configs/objectnav/lock.json'


def publish(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def index_split(path):
    records = []
    counts = Counter()
    files = sorted(p for p in path.glob('content/*.json.gz') if not p.name.startswith('._'))
    if not files and (path / (path.name + '.json.gz')).is_file():
        files = [path / (path.name + '.json.gz')]
    for file in files:
        raw = file.read_bytes()
        data = json.loads(gzip.decompress(raw))
        episodes = data.get('episodes', [])
        categories = Counter(ep.get('object_category') for ep in episodes)
        counts.update(categories)
        scenes = sorted({ep['scene_id'].removeprefix('data/scene_datasets/') for ep in episodes})
        records.append(dict(path=str(file),sha256=hashlib.sha256(raw).hexdigest(),episodes=len(episodes),
                            scenes=scenes,categories=dict(categories),goal_sets=len(data.get('goals_by_category', {})),
                            children_goal_episodes=sum(bool(e.get('children_object_categories')) for e in episodes)))
    return dict(episodes=sum(r['episodes'] for r in records), categories=dict(counts), shards=records)


def copy_file(source, destination):
    source = source.resolve(strict=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    before = source.stat()
    hasher = hashlib.sha256()
    tmp = destination.with_suffix(destination.suffix + '.partial')
    with source.open('rb') as inp, tmp.open('wb') as out:
        while block := inp.read(8 * 1024 * 1024):
            hasher.update(block);out.write(block)
    if (before.st_size, before.st_mtime_ns) != (source.stat().st_size, source.stat().st_mtime_ns):
        raise ValueError('source asset changed during copy: ' + str(source))
    sha = hasher.hexdigest()
    if digest(tmp) != sha:
        raise ValueError('copied asset hash mismatch: ' + str(destination))
    tmp.replace(destination)
    return dict(source=str(source),path=str(destination),bytes=before.st_size,sha256=sha)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--assets', required=True, type=Path)
    parser.add_argument('--source-scenes', required=True, type=Path)
    args = parser.parse_args()
    assets = args.assets.resolve();official = assets / 'objectnav/official';downloads = official / 'downloads'
    lock = json.loads(LOCK.read_text())
    archives = lock['archives']
    official.mkdir(parents=True, exist_ok=True)
    report = dict(status='preparing_annotations', datasets={}, files=[], missing_meshes=[], missing_semantics=[])
    roots = {}
    for dataset, filename in (('hm3d_v2', 'hm3d-v2.zip'), ('hm3d_ovon', 'hm3d-ovon.tar.gz')):
        archive = downloads / filename
        source = archives[dataset]
        if not archive.is_file():
            parser.error(f"Download {source['url']} to {archive}")
        sha = digest(archive)
        if sha != source['sha256']:
            raise ValueError(f'Archive checksum mismatch: {archive}')
        extracted = official / dataset / sha
        extracted.mkdir(parents=True, exist_ok=True)
        if dataset == 'hm3d_v2':
            with zipfile.ZipFile(archive) as z:
                for member in z.infolist():
                    if '__MACOSX' in member.filename or Path(member.filename).name.startswith('._'):
                        continue
                    if not (extracted / member.filename).resolve().is_relative_to(extracted):
                        raise ValueError('unsafe zip entry')
                    z.extract(member, extracted)
        else:
            with tarfile.open(archive, 'r:gz') as tar:
                tar.extractall(extracted, filter='data')
        candidates = [d for d in extracted.rglob('train') if (d / 'train.json.gz').is_file() or (d / 'content').is_dir()]
        if len(candidates) != 1:
            raise ValueError(f'{dataset} train root ambiguous')
        roots[dataset] = candidates[0].parent
        report['datasets'][dataset] = dict(archive=str(archive), archive_sha256=sha,
                                           url=source['url'], root=str(roots[dataset]))
        publish(official / 'preparation-report.json', report)
    catalog = dict(format='habitat-objectnav-official-v1',scene_root=str(assets/'scene_datasets'),datasets={})
    report['status']='indexing_splits';publish(official/'preparation-report.json',report)
    scenes = set()
    for dataset, root in roots.items():
        body = 'stretch2023' if dataset == 'hm3d_v2' else 'stretch'
        profile = dict(PROFILES[body])
        if dataset == 'hm3d_ovon':
            profile['success_distance_m'] = .25
        splits = {}
        for name, expected in lock['datasets'][dataset].items():
            split = root / name
            indexed = index_split(split)
            if indexed['episodes'] != expected['episodes'] or len(indexed['shards']) != expected['shards']:
                raise ValueError(f'Incomplete ObjectNav split: {dataset}/{name}')
            splits[split.name] = indexed
            scenes.update(scene for s in indexed['shards'] for scene in s['scenes'])
            print(dataset,split.name,indexed['episodes'],len(indexed['shards']),flush=True)
        catalog['datasets'][dataset] = dict(root=str(root),profile=profile,splits=splits,
                                            default_split='val_unseen' if dataset=='hm3d_ovon' else 'val')
    catalog_path = official / 'catalog-ovon-geometry-v2.json'
    publish(catalog_path,catalog)
    publish(catalog_path.with_suffix('.lock.json'),dict(catalog_sha256=digest(catalog_path)))
    report['status']='copying_original_scene_assets';report['scene_paths']=len(scenes)
    publish(official/'preparation-report.json',report)
    sources = {}
    links = []
    for scene in sorted(scenes):
        src = args.source_scenes / scene
        if not src.is_file() and scene.startswith('hm3d_v0.2/'):
            src = args.source_scenes / scene.replace('hm3d_v0.2/','hm3d/',1)
        if not src.is_file():
            report['missing_meshes'].append(scene);continue
        if 'hm3d' in scene and not src.with_name(src.name.replace('.basis.glb','.semantic.glb')).is_file():
            report['missing_semantics'].append(scene)
        destination = assets/'scene_datasets'/scene
        for file in src.parent.iterdir():
            if not file.is_file() or file.suffix not in ('.glb','.txt','.json','.navmesh','.house'):
                continue
            dst = destination.parent/file.name
            real = str(file.resolve())
            if real not in sources:
                sources[real] = dst
            else:
                links.append((sources[real],dst))
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, record in enumerate(pool.map(lambda item: copy_file(Path(item[0]), item[1]),sources.items()),1):
            report['files'].append(record)
            if i%10==0:
                print('copied',i,'/',len(sources),flush=True);publish(official/'preparation-report.json',report)
    for source, destination in links:
        if source==destination:continue
        destination.parent.mkdir(parents=True,exist_ok=True)
        if destination.exists():
            if digest(destination)!=digest(source):raise ValueError('existing owned asset differs')
        else:
            os.link(source,destination)
        report['files'].append(dict(path=str(destination),hardlink_to=str(source),sha256=digest(source),bytes=source.stat().st_size))
    for family in ('hm3d','hm3d_v0.2'):
        src = args.source_scenes/family
        fallback = args.source_scenes/'hm3d' if family=='hm3d_v0.2' else src
        for config in fallback.glob('*.scene_dataset_config.json'):
            if config.is_file():report['files'].append(copy_file(config, assets/'scene_datasets'/family/config.name))
    report['status']='copied_and_verified';report['catalog_sha256']=digest(catalog_path)
    report['missing_navmeshes']=[scene for scene in sorted(scenes) if not (assets/'scene_datasets'/scene).with_suffix('.navmesh').is_file()]
    publish(official/'preparation-report.json',report)
    print('asset copy verified; missing meshes:',len(report['missing_meshes']),flush=True)


if __name__=='__main__':
    main()
