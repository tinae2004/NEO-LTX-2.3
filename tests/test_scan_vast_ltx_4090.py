import unittest
from scripts.scan_vast_ltx_4090 import evaluate_offer

class VastLtxOfferTests(unittest.TestCase):
    def good(self, gpu="RTX 4090", vram=24576):
        return {
            "id": 123, "gpu_name": gpu, "num_gpus": 1,
            "gpu_ram": vram, "gpu_total_ram": vram,
            "cpu_ram": 131072, "disk_space": 200, "dph_total": 0.35,
            "reliability": 0.999, "verified": True, "rentable": True,
            "rented": False, "inet_down": 1000, "inet_up": 500,
            "storage_cost": 0.10, "inet_down_cost": 0.01, "inet_up_cost": 0.01,
        }

    def test_4090_is_candidate_with_offloading_warning_tier(self):
        result = evaluate_offer(self.good())
        self.assertTrue(result["candidate"])
        self.assertEqual(result["vram_tier"], "24gb_candidate_offloading_required")
        self.assertTrue(result["filters"]["available_now"])
        self.assertFalse(result["safe_to_rent"])

    def test_3090_is_included_as_candidate(self):
        result = evaluate_offer(self.good("RTX 3090", 24576))
        self.assertTrue(result["candidate"])
        self.assertEqual(result["gpu"], "RTX 3090")

    def test_16gb_gpu_is_visible_but_experimental(self):
        result = evaluate_offer(self.good("RTX 4080", 16384))
        self.assertTrue(result["candidate"])
        self.assertEqual(result["vram_tier"], "16gb_experimental_offloading_required")

    def test_48gb_gpu_is_strong_vram_candidate(self):
        result = evaluate_offer(self.good("RTX A6000", 49152))
        self.assertTrue(result["candidate"])
        self.assertEqual(result["vram_tier"], "strong_vram_candidate")

    def test_multi_gpu_offer_is_not_single_gpu_candidate(self):
        offer = self.good()
        offer["num_gpus"] = 2
        self.assertFalse(evaluate_offer(offer)["candidate"])

    def test_low_ram_offer_is_not_candidate_but_is_reported(self):
        offer = self.good()
        offer["cpu_ram"] = 8192
        result = evaluate_offer(offer)
        self.assertFalse(result["candidate"])
        self.assertEqual(result["system_ram_gb"], 8)

    def test_missing_bandwidth_cost_is_not_assumed_free(self):
        offer = self.good()
        del offer["inet_down_cost"]
        result = evaluate_offer(offer)
        self.assertTrue(result["candidate"])
        self.assertIn("download_rate_usd_per_gb", result["unknown_cost_fields"])

    def test_unavailable_offer_is_not_candidate(self):
        offer = self.good()
        offer["rentable"] = False
        self.assertFalse(evaluate_offer(offer)["candidate"])

    def test_download_estimate_uses_46gb_checkpoint(self):
        result = evaluate_offer(self.good())
        self.assertAlmostEqual(result["estimated_46gb_checkpoint_download_usd"], 0.46)

if __name__ == "__main__":
    unittest.main()
