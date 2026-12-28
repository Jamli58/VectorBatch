import csv
import os
import tempfile
import unittest
from pathlib import Path

from vbsim.bench import (Rate, hashlib_rate, host_info, measure, parse_speed, require_rates, speed_commands,
                         write_host, write_rates)

# `openssl speed -mr -seconds 1 rsa2048 ed25519` and `... -bytes 65536 -evp sha256`, OpenSSL 3.6.4
OPENSSL_36 = """+DTP:rsa2048:decaps:1
+R17:3106:rsa2048:1.00
+DTP:rsa2048:signs:1
+R19:3099:rsa2048:1.00
+DTP:rsa2048:verify:1
+R20:118081:rsa2048:1.00
+F2:2:2048:3137.000000:120848.000000:115360.000000:3082.178218
+F6:0:253:Ed25519:64781.000000:25628.000000
+F9:2:39.603960:107576.000000:3106.000000
+F10:2:47.524752:3099.000000:118081.000000
+DT:sha256:1:65536
+R:51165:sha256:1.000000
+H:65536
+F:25:sha256:3353149440.00
"""

# the shorter lines of OpenSSL 3.0 (Ubuntu 22.04), with two block sizes in one run
OPENSSL_30 = """+H:64:1024
+F:21:SHA2-256:123456789.00:987654321.00
+F2:2:2048:1500.500000:50000.250000
+F6:0:253:Ed25519:20000.000000:7000.000000
"""


class ParseTest(unittest.TestCase):
    def test_openssl_36(self):
        rates = parse_speed(OPENSSL_36)
        self.assertEqual(rates, (
            Rate("rsa2048", "sign", 2048, 3137.0, "openssl"),
            Rate("rsa2048", "verify", 2048, 120848.0, "openssl"),
            Rate("ed25519", "sign", 253, 64781.0, "openssl"),
            Rate("ed25519", "verify", 253, 25628.0, "openssl"),
            Rate("sha256", "hash", 65536, 51165.0, "openssl"),
        ))
        self.assertAlmostEqual(rates[0].microseconds, 1e6 / 3137.0)

    def test_openssl_30(self):
        rates = {(r.primitive, r.operation, r.size): r.per_second for r in parse_speed(OPENSSL_30)}
        self.assertEqual(rates[("rsa2048", "sign", 2048)], 1500.5)
        self.assertEqual(rates[("rsa2048", "verify", 2048)], 50000.25)
        self.assertEqual(rates[("ed25519", "verify", 253)], 7000.0)
        self.assertAlmostEqual(rates[("sha256", "hash", 64)], 123456789.0 / 64)
        self.assertAlmostEqual(rates[("sha256", "hash", 1024)], 987654321.0 / 1024)

    def test_malformed_output(self):
        for text in ("+F:21:sha256:12.0\n", "+F2:2:2048:abc:1\n", "+H:64:1024\n+F:21:sha256:12.0\n",
                     "+F6:0:253:Ed25519:1.0\n", "+H:0\n"):
            with self.assertRaises(ValueError, msg=text):
                parse_speed(text)

    def test_required_primitives(self):
        require_rates(parse_speed(OPENSSL_36))
        with self.assertRaises(ValueError) as caught:
            require_rates(parse_speed(OPENSSL_36.replace("+F6", "+X6")))
        self.assertIn("ed25519", str(caught.exception))


class CommandTest(unittest.TestCase):
    def test_commands(self):
        self.assertEqual(speed_commands("openssl", 3, (64, 65536)), (
            ("openssl", "speed", "-mr", "-seconds", "3", "rsa2048", "ed25519"),
            ("openssl", "speed", "-mr", "-seconds", "3", "-bytes", "64", "-evp", "sha256"),
            ("openssl", "speed", "-mr", "-seconds", "3", "-bytes", "65536", "-evp", "sha256"),
        ))
        with self.assertRaises(ValueError):
            speed_commands("openssl", 0, (64,))
        with self.assertRaises(ValueError):
            speed_commands("openssl", 1, (0,))
        with self.assertRaises(ValueError):
            speed_commands("openssl", 1, ())


class LocalTest(unittest.TestCase):
    def test_hashlib_rate(self):
        rate = hashlib_rate(65, 0.01)
        self.assertEqual((rate.primitive, rate.operation, rate.size, rate.source), ("sha256", "hash", 65, "hashlib"))
        self.assertGreater(rate.per_second, 0)
        with self.assertRaises(ValueError):
            hashlib_rate(0, 0.01)

    def test_host_info(self):
        info = host_info("openssl")
        self.assertTrue({"platform", "machine", "cpu", "cpus", "memory_bytes", "python", "openssl",
                         "python_openssl"} <= set(info))
        self.assertTrue(all(isinstance(v, str) and v for v in info.values()))

    def test_csv_round_trip(self):
        rates = parse_speed(OPENSSL_36)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "crypto.csv"
            write_rates(path, rates)
            with path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            host = Path(folder) / "host.csv"
            write_host(host, {"cpu": "test"})
            self.assertIn("cpu,test", host.read_text())
        self.assertEqual(len(rows), len(rates))
        self.assertEqual(rows[0]["primitive"], "rsa2048")
        self.assertAlmostEqual(float(rows[0]["microseconds"]), 1e6 / 3137.0, places=3)


@unittest.skipUnless(os.environ.get("VBSIM_SLOW"), "runs openssl speed; set VBSIM_SLOW=1")
class MeasureTest(unittest.TestCase):
    def test_measure(self):
        rates = measure("openssl", 1, (64,), 0.05)
        require_rates(rates)
        self.assertTrue(any(r.source == "hashlib" for r in rates))


if __name__ == "__main__":
    unittest.main()
