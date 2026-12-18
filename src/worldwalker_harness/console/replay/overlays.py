from types import SimpleNamespace
from worldwalker_harness.control import visual_navigation_tools as VNT
from worldwalker_harness.console.frames import FramesMethods


def environment(pose, camera):
    x, y, z = pose['position']
    state = SimpleNamespace(position=[x,y,z], rotation=SimpleNamespace(**dict(zip('wxyz',pose['rotation_wxyz']))),
                            sensor_states={'rgb': SimpleNamespace(position=[x,y+camera['camera_height_m'],z])})
    return SimpleNamespace(sim=SimpleNamespace(get_agent_state=lambda:state),
                           _geom={'hfov':camera['hfov_deg']})


def resolve_target(target, obs, camera):
    env = environment(target['source_pose'], camera)
    kind = target['kind']
    try:
        u,v,depth,size = (VNT.point_sample if kind=='point' else VNT.bbox_sample)(obs,target['coords'])
        right,down,forward = VNT.local_waypoint(u,v,depth,size,VNT.camera_hfov(env))
        xz,_ = VNT.target_habitat_xz(env,right,forward)
        return dict(kind=kind,world_xyz=[xz[0],VNT.camera_world_y(env)-down,xz[1]],
                    goal_radius_m=VNT.POINT_GOAL_RADIUS_M if kind=='point' else VNT.BBOX_GOAL_RADIUS_M)
    except ValueError:
        return dict(kind='invalid',coords=target['coords'])


def draw_target(image, pose, camera, obs, marker):
    display = FramesMethods()
    if marker['kind']=='invalid':
        target=pose['visual_target']
        if target['kind']=='point' and all(pose[k]==target['source_pose'][k] for k in ('position','rotation_wxyz')):
            return display._draw_invalid_screen_point(image,marker['coords'])
        return image
    return display.visual_target_frame(environment(pose,camera),obs,image,marker)
