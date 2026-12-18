

def default_profile():
    import os

    return os.environ.get("OBJECTNAV_CAMERA_PROFILE", "r2r")


def camera_spec(row, profile=None):
    if profile is None:
        profile = default_profile()
    camera = dict(row["camera"])
    if profile == "r2r":
        camera.update(width=640, height=480, hfov_deg=120.0)
    elif profile == "four-view":
        from worldwalker_harness.simulators.four_views import HFOV

        camera.update(width=640, height=480, hfov_deg=HFOV)
    elif profile != "source":
        raise ValueError(f"Unknown ObjectNav camera profile: {profile!r}")
    return camera
