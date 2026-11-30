import unittest

from kvplan import GPUS, MODELS, Model, min_gpus, plan


class PlanTests(unittest.TestCase):
    def test_llama8b_kv_per_token(self):
        # 2 * 32 layers * 8 kv heads * 128 dim * 2 bytes = 131072 bytes = 128 KiB
        self.assertEqual(MODELS["llama-3.1-8b"].kv_elems_per_token() * 2, 131072)

    def test_mla_is_much_smaller(self):
        ds = MODELS["deepseek-v3"].kv_elems_per_token()
        self.assertEqual(ds, 61 * 576)
        mha_equiv = 2 * 61 * 128 * 128
        self.assertLess(ds * 50, mha_equiv)

    def test_70b_does_not_fit_one_h100_bf16(self):
        self.assertFalse(plan(MODELS["llama-3.1-70b"], GPUS["h100"]).fits)

    def test_70b_fits_with_tp(self):
        r = plan(MODELS["llama-3.1-70b"], GPUS["h100"], tp=4)
        self.assertTrue(r.fits)
        self.assertGreater(r.max_concurrent_seqs, 0)

    def test_quant_helps(self):
        m, g = MODELS["llama-3.1-70b"], GPUS["h200"]
        self.assertGreater(plan(m, g, weight_dtype="fp8", kv_dtype="fp8").max_concurrent_seqs,
                           plan(m, g).max_concurrent_seqs)

    def test_batching_increases_throughput(self):
        r = plan(MODELS["llama-3.1-8b"], GPUS["h100"])
        self.assertGreater(r.decode_tok_s_batch, r.decode_tok_s_single)

    def test_min_gpus(self):
        n = min_gpus(MODELS["llama-3.1-405b"], GPUS["h100"], seqs=8, context=8192,
                     weight_dtype="fp8")
        self.assertIn(n, (8, 16))

    def test_custom(self):
        m = Model("tiny", 1.0, 16, 4, 64)
        self.assertTrue(plan(m, GPUS["rtx4090"]).fits)


if __name__ == "__main__":
    unittest.main()
