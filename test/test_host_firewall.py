"""Host firewall YAML keys must be tuples so denials actually apply."""

import nasim


def test_tiny_host_firewall_denies_ssh_from_listed_host():
    env = nasim.make_benchmark("tiny")
    host = env.network.hosts[(2, 0)]

    assert (1, 0) in host.firewall
    assert host.firewall[(1, 0)] == ["ssh"]
    assert host.traffic_permitted((1, 0), "ssh") is False
    assert host.traffic_permitted((3, 0), "ssh") is True
