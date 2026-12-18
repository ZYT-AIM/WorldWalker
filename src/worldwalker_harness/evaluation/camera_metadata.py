

def record_camera(result, row, runtime):
    if row.get('dataset') != 'objectnav':
        return
    from worldwalker_harness.simulators.objectnav.camera import camera_spec
    profile = runtime['camera_profile']
    camera = runtime['camera']
    if camera != camera_spec(row, profile):
        raise ValueError('ObjectNav runtime camera differs from its declared profile')
    result.update(source_camera=dict(row['camera']), camera=dict(camera), camera_profile=profile)


def matches_row(result, row, *, camera_profile=None):
    for key, value in row.items():
        actual = result.get(key)
        if key == 'camera' and row.get('dataset') == 'objectnav':
            actual = result.get('source_camera', actual)
        if actual != value:
            return False
    if row.get('dataset') == 'objectnav' and 'source_camera' in result:
        from worldwalker_harness.simulators.objectnav.camera import camera_spec
        if result.get('camera_profile') not in ('r2r', 'source'):
            return False
        if camera_profile is not None and result['camera_profile'] != camera_profile:
            return False
        if result.get('camera') != camera_spec(row, result['camera_profile']):
            return False
    return True
