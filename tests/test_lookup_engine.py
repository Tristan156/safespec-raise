"""Execution-protocol tests; these do not measure GPU acceleration."""

import importlib.util
import random
from types import SimpleNamespace
import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from safespec.lookup_engine import SuffixIndex, decode_lookup


class MockCache:
    def __init__(self):
        self.tokens = []

    def get_seq_length(self):
        return len(self.tokens)

    def crop(self, length):
        assert 0 <= length <= len(self.tokens)
        del self.tokens[length:]


class MockLM:
    def __init__(self, next_token, vocab=32):
        self.next_token = next_token
        self.vocab = vocab
        self.calls = []

    def parameters(self):
        return iter([torch.zeros(1)])

    def __call__(self, input_ids, past_key_values=None, use_cache=True):
        past = past_key_values if past_key_values is not None else MockCache()
        incoming = input_ids[0].tolist()
        self.calls.append((list(past.tokens), incoming))
        rows = []
        for token in incoming:
            past.tokens.append(token)
            row = torch.full((self.vocab,), -10.0)
            row[self.next_token(past.tokens)] = 10.0
            rows.append(row)
        return SimpleNamespace(logits=torch.stack(rows).unsqueeze(0),
                               past_key_values=past)


def reference(next_token, prompt, length, eos=()):
    prefix = list(prompt)
    result = []
    for _ in range(length):
        token = next_token(prefix)
        result.append(token)
        prefix.append(token)
        if token in eos:
            break
    return result


@unittest.skipIf(torch is None, "PyTorch is needed for executor tests")
class SuffixIndexTests(unittest.TestCase):
    def test_current_suffix_cannot_match_itself(self):
        self.assertEqual(SuffixIndex([1, 2, 3, 4]).propose(8), ([], 0))

    def test_newest_occurrence_with_known_following_tokens(self):
        index = SuffixIndex([1, 2, 8, 9, 1, 2, 7, 6, 1, 2], 2, 2)
        self.assertEqual(index.propose(3), ([7, 6, 1], 2))

    def test_longest_suffix_takes_priority(self):
        index = SuffixIndex([1, 2, 3, 7, 1, 2, 9, 1, 2, 3], 2, 4)
        self.assertEqual(index.propose(2), ([7, 1], 3))

    def test_constant_history_has_full_depth_instead_of_one_token(self):
        index = SuffixIndex([1] * 40, 2, 8)
        self.assertEqual(index.propose(8), ([1] * 8, 8))
        # The earliest occurrence also supports depths beyond the recent list.
        self.assertEqual(index.propose(24), ([1] * 24, 8))

    def test_periodic_history_keeps_a_complete_continuation(self):
        index = SuffixIndex([1, 2, 3] * 20, 2, 8)
        self.assertEqual(index.propose(8), ([1, 2, 3, 1, 2, 3, 1, 2], 8))

    def test_incremental_update_matches_bruteforce(self):
        rng = random.Random(17)
        index = SuffixIndex([], 1, 5)
        tokens = []
        for _ in range(120):
            token = rng.randrange(4)
            tokens.append(token)
            index.append(token)
            expected = ([], 0)
            for width in range(min(5, len(tokens)), 0, -1):
                suffix = tokens[-width:]
                best = []
                for start in range(len(tokens) - width - 1, -1, -1):
                    if tokens[start:start + width] == suffix:
                        candidate = tokens[start + width:start + width + 4]
                        if len(candidate) == 4:
                            best = candidate
                            break
                        if len(candidate) > len(best):
                            best = candidate
                if best:
                    expected = best, width
                if expected[0]:
                    break
            self.assertEqual(index.propose(4), expected)


@unittest.skipIf(torch is None, "PyTorch is needed for executor tests")
class LookupExecutorTests(unittest.TestCase):
    @staticmethod
    def cyclic(prefix):
        return {1: 2, 2: 3, 3: 1}.get(prefix[-1], 1)

    def test_ar_uses_same_protocol_without_extra_last_forward(self):
        model = MockLM(self.cyclic)
        result = decode_lookup(model, [1, 2, 3], max_new_tokens=7, max_k=0)
        self.assertEqual(result["tokens"], [1, 2, 3, 1, 2, 3, 1])
        self.assertEqual(result["target_forwards"], 6)
        self.assertEqual(len(model.calls), 7)  # one prefill, six decode calls
        self.assertEqual(result["final_cache_length"], 9)
        self.assertAlmostEqual(result["total_seconds"], result["setup_seconds"] +
                               result["prefill_seconds"] + result["decode_seconds"])

    def test_fully_accepted_block_commits_root_plus_candidates(self):
        model = MockLM(self.cyclic)
        observed = []
        result = decode_lookup(model, [1, 2, 3, 1, 2, 3], max_new_tokens=10,
                               max_k=3, min_match=2, max_match=2,
                               observe=lambda *args: observed.append(args))
        self.assertEqual(result["tokens"], reference(self.cyclic, [1, 2, 3, 1, 2, 3], 10))
        first = result["rounds"][0]
        self.assertEqual(first["chosen_k"], 3)
        self.assertEqual(first["matched"], 3)
        self.assertEqual(first["committed"], 4)
        self.assertLess(result["target_forwards"], 9)
        self.assertEqual(observed[0], (3, 3, 2))

    def test_rejection_crops_suffix_before_next_round(self):
        prompt = [1, 2, 9, 1]
        model = MockLM(self.cyclic)
        observed = []
        result = decode_lookup(model, prompt, max_new_tokens=12, max_k=4,
                               min_match=2, max_match=2,
                               observe=lambda *args: observed.append(args))
        self.assertEqual(result["tokens"], reference(self.cyclic, prompt, 12))
        self.assertEqual(result["rounds"][0]["matched"], 0)
        self.assertEqual(observed[0], (3, 0, 2))
        # [9, 1, 2] was the first proposal; only the pending root 2 survives.
        self.assertEqual(model.calls[2][0], prompt + [2])
        self.assertEqual(model.calls[2][1][0], 3)  # correction is next root

    def test_eos_inside_accepted_proposal_stops_immediately(self):
        truth = lambda prefix: {1: 2, 2: 9, 9: 1}.get(prefix[-1], 1)
        result = decode_lookup(MockLM(truth), [1, 2, 9, 1],
                               max_new_tokens=20, eos_token_ids=(8, 9),
                               max_k=8, min_match=2, max_match=2)
        self.assertEqual(result["tokens"], [2, 9])
        self.assertEqual(result["target_forwards"], 1)
        self.assertEqual(result["rounds"][0]["chosen_k"], 1)
        self.assertEqual(result["matched_tokens"], 1)

    def test_eos_pending_from_prefill_needs_no_decode_forward(self):
        result = decode_lookup(MockLM(lambda prefix: 9), [1, 2],
                               max_new_tokens=20, eos_token_ids=(9,), max_k=8)
        self.assertEqual(result["tokens"], [9])
        self.assertEqual(result["target_forwards"], 0)

    def test_eos_bonus_is_emitted_on_next_round(self):
        truth = lambda prefix: {1: 2, 2: 9, 9: 1}.get(prefix[-1], 1)
        prompt = [1, 2, 9]
        result = decode_lookup(MockLM(truth), prompt, max_new_tokens=20,
                               eos_token_ids=(9,), max_k=1, min_match=1, max_match=1)
        self.assertEqual(result["tokens"], [1, 2, 9])
        self.assertEqual(result["rounds"][0]["committed"], 2)
        self.assertFalse(result["rounds"][-1]["target_forward"])

    def test_budget_and_adaptive_depths_match_contextual_reference(self):
        truth = lambda prefix: (sum((j + 1) * x for j, x in enumerate(prefix))
                                + len(prefix) * 7) % 23
        prompts = [[1, 2, 1, 2], [4] * 12, list(range(10)) * 2]
        for prompt in prompts:
            for budget in (1, 2, 3, 7, 31):
                decisions = []

                def choose(available, remaining, bucket):
                    chosen = min(available, len(decisions) % 5)
                    decisions.append(chosen)
                    return chosen

                result = decode_lookup(MockLM(truth), prompt,
                                       max_new_tokens=budget, max_k=8,
                                       choose_k=choose)
                self.assertEqual(result["tokens"], reference(truth, prompt, budget))
                self.assertEqual(len(result["tokens"]), budget)
                self.assertEqual(result["target_forwards"],
                                 sum(r["target_forward"] for r in result["rounds"]))
                self.assertTrue(all(r["committed"] <= r["chosen_k"] + 1
                                    for r in result["rounds"]))

    def test_trace_can_be_disabled_and_zero_budget_does_no_work(self):
        model = MockLM(self.cyclic)
        result = decode_lookup(model, [1, 2], max_new_tokens=0)
        self.assertEqual(model.calls, [])
        self.assertEqual(result["tokens"], [])
        result = decode_lookup(model, [1, 2], max_new_tokens=9,
                               max_k=3, record_rounds=False)
        self.assertEqual(result["rounds"], [])
        self.assertEqual(result["tokens"], reference(self.cyclic, [1, 2], 9))

    def test_policy_cannot_return_an_unavailable_depth(self):
        with self.assertRaises(ValueError):
            decode_lookup(MockLM(self.cyclic), [1, 2], max_new_tokens=5,
                          choose_k=lambda available, remaining, bucket: available + 1)


@unittest.skipIf(torch is None or importlib.util.find_spec("transformers") is None,
                 "optional tiny random Transformers integration test")
class TinyTransformersTests(unittest.TestCase):
    def test_random_llama_mutable_cache_matches_ar(self):
        from transformers import LlamaConfig, LlamaForCausalLM

        torch.manual_seed(29)
        config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=2, num_attention_heads=2,
                             num_key_value_heads=1, max_position_embeddings=128,
                             attention_dropout=0.0)
        config._attn_implementation = "eager"
        model = LlamaForCausalLM(config).eval()
        for prompt in ([1, 2, 3] * 3, [1] * 7):
            ar = decode_lookup(model, prompt, max_new_tokens=18, max_k=0)
            speculative = decode_lookup(model, prompt, max_new_tokens=18, max_k=4)
            self.assertEqual(speculative["tokens"], ar["tokens"])


if __name__ == "__main__":
    unittest.main()
