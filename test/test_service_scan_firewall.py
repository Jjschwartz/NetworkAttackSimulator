"""Service scan must hide services blocked by the subnet firewall."""

import nasim
from nasim.envs.host_vector import HostVector


def _action(env, name, target):
    return next(
        a for a in env.action_space.actions
        if a.name == name and tuple(a.target) == target
    )


def _step_until_success(env, name, target, tries=40):
    action = _action(env, name, target)
    info = None
    obs = None
    for _ in range(tries):
        obs, _, _, _, info = env.step(action)
        if info["success"]:
            return obs, info
        if not (name.startswith("e_") or name.startswith("pe_")):
            break
    raise AssertionError(f"{name} {target} failed: {info}")


def test_medium_service_scan_hides_samba_across_subnet_firewall():
    env = nasim.make_benchmark("medium", fully_obs=False)
    env.reset(seed=0)

    for name, target in (
        ("e_http", (1, 0)),
        ("subnet_scan", (1, 0)),
        ("e_smtp", (2, 0)),
        ("pe_schtask", (2, 0)),
        ("subnet_scan", (2, 0)),
        ("e_http", (3, 1)),
        ("subnet_scan", (3, 1)),
    ):
        _step_until_success(env, name, target)

    assert env.network.firewall[(3, 5)] == ["ssh", "ftp"]
    assert env.network.hosts[(5, 0)].services["samba"]

    obs, info = _step_until_success(env, "service_scan", (5, 0))
    assert float(info["services"]["ssh"]) == 1.0
    assert float(info["services"]["samba"]) == 0.0

    obs_2d = obs.reshape(env.last_obs.shape())
    host_obs = HostVector(obs_2d[env.network.host_num_map[(5, 0)]])
    assert host_obs.is_running_service("ssh")
    assert not host_obs.is_running_service("samba")

    samba = _action(env, "e_samba", (5, 0))
    _, _, _, _, exploit = env.step(samba)
    assert exploit["success"] is False
