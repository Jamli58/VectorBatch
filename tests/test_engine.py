import random
import tempfile
import unittest
from pathlib import Path

from tests.test_bench import OPENSSL_36
from vbsim.bench import parse_speed, write_rates
from vbsim.event.cpu import CpuCosts, from_rates, load_costs, local_check_cost, path_length
from vbsim.event.engine import Message, Note, Record, Send, SetTimer, Step, simulate
from vbsim.event.network import NetworkConfig, propagation

SPEED = OPENSSL_36 + "+H:64\n+F:25:sha256:696801856.00\n"   # adds 10,887,529 calls/s on 64 bytes


class Quiet:
    """Starts without doing anything and notes every message and timer it gets."""
    def __init__(self, cost: float = 0.0, timer: tuple[str, float] | None = None):
        self.cost, self.timer_spec = cost, timer

    def start(self, state, now):
        return Step(state, 0.0, (SetTimer(*self.timer_spec),) if self.timer_spec else ())

    def receive(self, state, message, now):
        return Step(state + (message.kind,), self.cost, (Note("recv", message.kind),))

    def timer(self, state, name, now):
        return Step(state, 0.0, (Note("timer", name),))


class Sender(Quiet):
    def __init__(self, to: tuple[int, ...], size: int, cost: float = 0.0, delay: float = 0.0):
        super().__init__()
        self.to, self.size, self.send_cost, self.delay = to, size, cost, delay

    def start(self, state, now):
        return Step(state, self.send_cost, (Send(Message("PING", self.index, self.size), self.to, self.delay),))


def sender(index: int, *args, **kwargs) -> Sender:
    node = Sender(*args, **kwargs)
    node.index = index
    return node


class Replier(Quiet):
    def receive(self, state, message, now):
        return Step(state, 0.002, (Send(Message("PONG", 1, 500), (0,)),))


class EngineTest(unittest.TestCase):
    def run_nodes(self, nodes, net, starts=None):
        return simulate(nodes, [()] * len(nodes), starts or [0.0] * len(nodes), net, random.Random(1))

    def test_ping_pong_timing(self):
        net = NetworkConfig(latency=0.01, uplink=1e6, downlink=2e6)
        log = self.run_nodes([sender(0, (1,), 1000, cost=0.001), Replier()], net)
        # 0.001 CPU, 0.001 uplink, 0.01 latency, 0.0005 downlink; then 0.002 CPU, 0.0005, 0.01, 0.00025
        [record] = log.records
        self.assertEqual((record.node, record.key, record.value), (0, "recv", "PONG"))
        self.assertAlmostEqual(record.time, 0.02525)
        self.assertEqual((dict(log.sent_bytes[0]), dict(log.sent_bytes[1])), ({"PING": 1000}, {"PONG": 500}))
        self.assertEqual((dict(log.sent_messages[0]), dict(log.sent_messages[1])), ({"PING": 1}, {"PONG": 1}))
        self.assertEqual(log.cpu_busy, (0.001, 0.002))

    def test_uplink_serializes_a_broadcast(self):
        net = NetworkConfig(latency=0.01, uplink=1e6)
        log = self.run_nodes([sender(0, (1, 2, 3), 1000), Quiet(), Quiet(), Quiet()], net)
        times = {r.node: r.time for r in log.records}
        for node, expected in ((1, 0.011), (2, 0.012), (3, 0.013)):
            self.assertAlmostEqual(times[node], expected)
        self.assertEqual(dict(log.sent_bytes[0]), {"PING": 3000})

    def test_downlink_is_first_in_first_out(self):
        net = NetworkConfig(latency=0.01, downlink=1e6)
        log = self.run_nodes([sender(0, (2,), 1000), sender(1, (2,), 1000), Quiet()], net)
        self.assertEqual([round(r.time, 9) for r in log.records], [0.011, 0.012])

    def test_cpu_queue_and_timers(self):
        net = NetworkConfig(latency=0.01)
        nodes = [sender(0, (1,), 10), Quiet(cost=0.005, timer=("t", 0.012)), sender(2, (1,), 10)]
        log = self.run_nodes(nodes, net)
        self.assertEqual([(r.key, round(r.time, 9)) for r in log.records],
                         [("recv", 0.015), ("recv", 0.02), ("timer", 0.02)])
        self.assertEqual(log.states[1], ("PING", "PING"))
        self.assertAlmostEqual(log.cpu_busy[1], 0.01)

    def test_delayed_send_and_late_start(self):
        net = NetworkConfig(latency=0.01)
        log = self.run_nodes([sender(0, (1,), 10, delay=0.05), Quiet()], net, starts=[0.1, 0.0])
        self.assertAlmostEqual(log.records[0].time, 0.16)
        never = self.run_nodes([sender(0, (1,), 10), Quiet()], net, starts=[None, 0.0])
        self.assertEqual(never.records, ())

    def test_record_type(self):
        self.assertEqual(Record(1, 0.5, "k", 3).key, "k")

    def test_nodes_on_one_host_share_its_cpu_and_uplink(self):
        net = NetworkConfig(latency=0.01, uplink=1e6)
        # nodes 0 and 1 run on host 0, node 2 on host 1: node 1 waits for host 0's CPU and uplink
        nodes = [sender(0, (2,), 1000, cost=0.001), sender(1, (2,), 1000, cost=0.001), Quiet()]
        log = simulate(nodes, [()] * 3, [0.0] * 3, net, random.Random(1), hosts=(0, 0, 1))
        self.assertEqual([round(r.time, 9) for r in log.records], [0.012, 0.013])
        self.assertEqual(log.cpu_busy, (0.002, 0.0))
        self.assertEqual((dict(log.sent_bytes[0]), dict(log.sent_bytes[1])), ({"PING": 2000}, {}))
        with self.assertRaises(ValueError):   # nodes on one host do not message each other
            simulate([sender(0, (1,), 10), Quiet()], [()] * 2, [0.0] * 2, net, random.Random(1), hosts=(0, 0))
        with self.assertRaises(ValueError):
            simulate([Quiet()], [()], [0.0], net, random.Random(1), hosts=(0, 1))


class NetworkTest(unittest.TestCase):
    def test_policies(self):
        rng = random.Random(2)
        hold = NetworkConfig(latency=0.01, gst=5.0, pre_gst="hold")
        self.assertAlmostEqual(propagation(hold, rng, 0, 1, 1.0), 5.01)
        self.assertAlmostEqual(propagation(hold, rng, 0, 1, 6.0), 6.01)
        none = NetworkConfig(latency=0.01, gst=5.0)
        self.assertAlmostEqual(propagation(none, rng, 0, 1, 1.0), 1.01)
        split = NetworkConfig(latency=0.01, gst=5.0, pre_gst="partition", side=0b0011)
        self.assertAlmostEqual(propagation(split, rng, 0, 1, 1.0), 1.01)
        self.assertAlmostEqual(propagation(split, rng, 0, 2, 1.0), 5.01)
        noisy = NetworkConfig(latency=0.01, jitter=0.02, gst=5.0, pre_gst="random", pre_gst_max=10.0)
        for depart in (0.0, 1.0, 4.9, 7.0):
            arrival = propagation(noisy, rng, 0, 1, depart)
            self.assertGreaterEqual(arrival, depart + 0.01)
            self.assertLessEqual(arrival, max(depart, 5.0) + 0.03)

    def test_invalid_configurations(self):
        for kwargs in ({"latency": -1.0}, {"uplink": 0.0}, {"pre_gst": "chaos"}, {"jitter": -0.1}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                NetworkConfig(**kwargs)
        self.assertAlmostEqual(NetworkConfig(latency=0.02, jitter=0.01).delta, 0.03)


class CpuTest(unittest.TestCase):
    def test_costs_from_openssl_rates(self):
        costs = from_rates(parse_speed(SPEED), "rsa2048", entry=2e-9)
        self.assertAlmostEqual(costs.sign, 1 / 3137.0)
        self.assertAlmostEqual(costs.verify, 1 / 120848.0)
        self.assertAlmostEqual(costs.hash_byte, 1 / 3353149440.0)
        self.assertAlmostEqual(costs.hash_node, 1 / 10887529.0)
        self.assertEqual(costs.entry, 2e-9)
        ed = from_rates(parse_speed(SPEED), "ed25519")
        self.assertAlmostEqual(ed.verify, 1 / 25628.0)
        with self.assertRaises(ValueError):
            from_rates(parse_speed(SPEED), "dsa1024")

    def test_local_check(self):
        costs = CpuCosts(sign=1e-4, verify=1e-5, hash_byte=1e-9, hash_node=1e-7, entry=1e-9)
        self.assertEqual([path_length(m) for m in (1, 2, 400, 1024, 1025)], [0, 1, 9, 10, 11])
        self.assertAlmostEqual(local_check_cost(costs, 267, 400, 65536), 267 * (65536e-9 + 9e-7))
        with self.assertRaises(ValueError):
            CpuCosts(sign=-1.0, verify=0.0, hash_byte=0.0, hash_node=0.0)

    def test_load_from_csv(self):
        rates = parse_speed(SPEED)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "crypto.csv"
            write_rates(path, rates)
            self.assertEqual(load_costs(path, "ed25519"), from_rates(rates, "ed25519"))


if __name__ == "__main__":
    unittest.main()
