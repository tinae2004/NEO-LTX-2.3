import unittest
from scripts.scan_vast_ltx_4090 import evaluate_offer

class VastLtxOfferTests(unittest.TestCase):
    def good(self):
        return {
            "id": 123, "gpu_name": "RTX 4090", "gpu_ram": 24576,
            "cpu_ram": 131072, "disk_space": 200, "dph_total": 0.35,
            "reliability": 0.999, "verified": True, "rentable": True,
            "rented": False, "inet_down": 1000, "inet_up": 500,
            "storage_cost": 0.0001, "inet_down_cost": 0.01, "inet_up_cost": 0.01,
        }

    def test_good_offer_is_hardware_and_cost_eligible(self):
        result = evaluate_offer(self.good())
        self.assertTrue(result["hardware_eligible"])
        self.assertTrue(result["paid_download_ready"])

    def test_wrong_gpu_rejected(self):
        offer = self.good()
        offer["gpu_name"] = "RTX 3090"
        self.assertFalse(evaluate_offer(offer)["hardware_eligible"])

    def test_low_ram_rejected(self):
        offer = self.good()
        offer["cpu_ram"] = 32768
        self.assertFalse(evaluate_offer(offer)["hardware_eligible"])

    def test_missing_bandwidth_cost_never_assumed_free(self):
        offer = self.good()
        del offer["inet_down_cost"]
        result = evaluate_offer(offer)
        self.assertTrue(result["hardware_eligible"])
        self.assertFalse(result["paid_download_ready"])
        self.assertIn("download_bandwidth_rate", result["unknown_cost_fields"])

    def test_rented_offer_rejected(self):
        offer = self.good()
        offer["rented"] = True
        self.assertFalse(evaluate_offer(offer)["hardware_eligible"])

if __name__ == "__main__":
    unittest.main()
