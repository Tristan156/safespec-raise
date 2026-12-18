# Adapted from Tristan156/safespec-raise@68e10494867d20909fde1e33e62e38f1f6b9a2f7 safespec/lookup_engine.py
# MIT License
#
# Copyright (c) 2026 Wentao Yin
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""A shared greedy executor for AR and prompt-lookup speculation.

Prompt lookup and the pending-token speculative loop are established techniques;
this module is an experimental execution substrate, not a new decoding rule.
``max_k=0`` runs AR through exactly the same target forward/cache helpers.

After prefill, the target has selected one pending token whose KV is not yet
materialized. A round processes ``[pending] + candidates`` in one target call,
commits the pending token and the matching candidate prefix, and leaves the
correction/bonus token pending for the next round. Thus k candidates cost one
target block of width k+1 and can commit up to k+1 tokens.

For the ablation, split_repair=True splits ONLY a correction followed by a
nonempty candidate into two calls. Otherwise all modes share the original loop.

Greedy equivalence assumes identical mathematical target logits. Different
finite-precision execution shapes may still produce different greedy tokens;
benchmarks must report actual token comparisons rather than assume bit identity.
"""

from __future__ import annotations

import time
from typing import Callable, Iterable, Optional, Sequence

import torch


class SuffixIndex:
    """Incremental longest-suffix lookup over committed token IDs.

Each entry keeps its earliest occurrence and up to eight recent occurrences
with at least one *known* following token. The current suffix cannot match
itself. Lookup prefers the newest occurrence with a full requested continuation;
otherwise it uses the longest available one. Keeping an older occurrence avoids
collapsing every proposal to one token in periodic text. Appending a token adds
only O(max_match) windows and lookup never scans the whole prompt.
    """

    def __init__(self, tokens: Sequence[int], min_match: int = 2,
                 max_match: int = 8):
        if min_match < 1 or max_match < min_match:
            raise ValueError("require 1 <= min_match <= max_match")
        self.min_match = min_match
        self.max_match = max_match
        self.tokens: list[int] = []
        self._positions: dict[int, dict[tuple[int, ...], list[int]]] = {
            width: {} for width in range(min_match, max_match + 1)
        }
        self.extend(tokens)

    def append(self, token: int) -> None:
        self.tokens.append(int(token))
        size = len(self.tokens)
        for width in range(self.min_match, min(self.max_match, size - 1) + 1):
            start = size - width - 1
            key = tuple(self.tokens[start:start + width])
            positions = self._positions[width].setdefault(key, [])
            if len(positions) == 9:
                del positions[1]  # preserve the earliest and eight newest
            positions.append(start)

    def extend(self, tokens: Iterable[int]) -> None:
        for token in tokens:
            self.append(token)

    def propose(self, max_tokens: int) -> tuple[list[int], int]:
        if max_tokens <= 0:
            return [], 0
        for width in range(min(self.max_match, len(self.tokens)),
                           self.min_match - 1, -1):
            key = tuple(self.tokens[-width:])
            positions = self._positions[width].get(key)
            if positions:
                best = []
                for start in reversed(positions):
                    offset = start + width
                    candidate = self.tokens[offset:offset + max_tokens]
                    if len(candidate) == max_tokens:
                        return candidate, width
                    if len(candidate) > len(best):
                        best = candidate
                return best, width
        return [], 0


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _crop_cache(past, length: int):
    """Crop mutable DynamicCache, including older per-layer crop adapters."""
    if hasattr(past, "crop"):
        past.crop(length)
    else:
        for layer in past.layers:
            layer.crop(length)
    return past


@torch.inference_mode()
def decode_lookup(
    model,
    prompt_ids: Sequence[int],
    max_new_tokens: int = 128,
    eos_token_ids: Iterable[int] = (),
    choose_k: Optional[Callable[[int, int, int], int]] = None,
    max_k: int = 8,
    min_match: int = 2,
    max_match: int = 8,
    observe: Optional[Callable[[int, int, int], None]] = None,
    record_rounds: bool = True,
    split_repair: bool = False,
) -> dict:
    """Decode one unpadded prompt, without sampling or logits processors.

``choose_k(available, remaining, bucket)`` selects a prefix of the retrieved
continuation; its output must be in ``[0, min(available, remaining-1)]``.
The bucket is the longest matched suffix length. ``observe(k, matched, bucket)``
receives only tested candidates: a rejected suffix remains unobserved. Callers
must not update survival estimates from AR/no-candidate rounds.

Timings are synchronized wall-clock seconds. ``decode_seconds`` includes lookup,
policy, verification, cache maintenance and optional trace recording, excluding
prefill and initial index construction. ``total_seconds`` includes all three
phases. ``target_forwards`` excludes prefill and a terminal pending token can be
emitted without an unnecessary extra forward. No draft-model prefill is used.
    """
    if not prompt_ids:
        raise ValueError("prompt_ids must contain at least one token")
    if max_new_tokens < 0 or max_k < 0:
        raise ValueError("max_new_tokens and max_k must be nonnegative")
    eos_ids = set(eos_token_ids)
    if max_new_tokens == 0:
        return dict(tokens=[], decode_seconds=0.0, prefill_seconds=0.0,
                    setup_seconds=0.0, total_seconds=0.0, rounds=[],
                    target_forwards=0, proposed_tokens=0, matched_tokens=0,
                    committed_tokens=0, final_cache_length=0)

    device = next(model.parameters()).device
    _sync(device)
    started = time.perf_counter()
    prompt = torch.tensor([list(prompt_ids)], device=device, dtype=torch.long)
    # An AR run does not pay lookup/index setup or maintenance costs.
    index = SuffixIndex(prompt_ids, min_match, max_match) if max_k else None
    _sync(device)
    setup_done = time.perf_counter()

    output = model(input_ids=prompt, past_key_values=None, use_cache=True)
    past = output.past_key_values
    pending = int(output.logits[0, -1].argmax().item())
    del output
    _sync(device)
    prefill_done = time.perf_counter()

    generated: list[int] = []
    rounds: list[dict] = []
    target_forwards = proposed_tokens = matched_tokens = 0
    prompt_length = len(prompt_ids)
    repair = False  # true only after rejecting an actual proposal

    while len(generated) < max_new_tokens:
        remaining = max_new_tokens - len(generated)
        # The final known token needs no KV materialization. This fast path is
        # shared by AR and speculative runs and includes EOS at the root.
        if remaining == 1 or pending in eos_ids:
            generated.append(pending)
            if record_rounds:
                rounds.append(dict(chosen_k=0, available=0, matched=0, bucket=0,
                                   committed=1, target_forward=False, calls=0,
                                   repair=repair, candidate_ids=[],
                                   output_position=len(generated) - 1))
            break

        available_tokens, bucket = [], 0
        if index is not None:
            index.append(pending)
            available_tokens, bucket = index.propose(min(max_k, remaining - 1))
            # Tokens after the first EOS cannot contribute useful continuation.
            for position, token in enumerate(available_tokens):
                if token in eos_ids:
                    available_tokens = available_tokens[:position + 1]
                    break
        available = len(available_tokens)
        chosen = (choose_k(available, remaining, bucket) if choose_k is not None
                  else available)
        if not isinstance(chosen, int) or not 0 <= chosen <= min(available, remaining - 1):
            raise ValueError("choose_k must select an integer available prefix")
        candidates = available_tokens[:chosen]

        block = torch.tensor([[pending] + candidates], device=device, dtype=torch.long)
        # Identical proposals, cache and stopping logic. In split mode, invoke
        # the target on the known correction first, then its candidate suffix.
        # Keep the first argmax on device; both modes transfer predictions once.
        split = bool(split_repair and repair and chosen)
        if split:
            output = model(input_ids=block[:, :1], past_key_values=past, use_cache=True)
            past = output.past_key_values
            first = output.logits[0].argmax(dim=-1)
            del output
            target_forwards += 1
            block = block[:, 1:]
        output = model(input_ids=block, past_key_values=past, use_cache=True)
        past = output.past_key_values
        predicted_ids = output.logits[0].argmax(dim=-1)
        if split:
            predicted_ids = torch.cat((first, predicted_ids), dim=0)
            del first
        predictions = predicted_ids.tolist()
        del output, predicted_ids
        target_forwards += 1
        matched = 0
        while matched < chosen and candidates[matched] == predictions[matched]:
            matched += 1

        committed = [pending] + candidates[:matched]
        # available_tokens was EOS-truncated; keep this explicit so commit and
        # cache length follow the same stopping rule for every candidate source.
        for position, token in enumerate(committed):
            if token in eos_ids:
                committed = committed[:position + 1]
                matched = position
                break

        generated.extend(committed)
        past = _crop_cache(past, prompt_length + len(generated))
        if index is not None:
            index.extend(committed[1:])  # the root was indexed before lookup
        proposed_tokens += chosen
        matched_tokens += matched
        if observe is not None and chosen:
            observe(chosen, matched, bucket)
        if record_rounds:
            rounds.append(dict(chosen_k=chosen, available=available, matched=matched,
                               bucket=bucket, committed=len(committed),
                               target_forward=True, calls=1 + int(split),
                               repair=repair, candidate_ids=candidates,
                               output_position=len(generated) - len(committed)))
        if committed[-1] in eos_ids or len(generated) >= max_new_tokens:
            break
        repair = matched < chosen
        pending = int(predictions[matched])

    _sync(device)
    ended = time.perf_counter()
    return dict(tokens=generated, decode_seconds=ended - prefill_done,
                prefill_seconds=prefill_done - setup_done,
                setup_seconds=setup_done - started, total_seconds=ended - started,
                rounds=rounds, target_forwards=target_forwards,
                proposed_tokens=proposed_tokens, matched_tokens=matched_tokens,
                committed_tokens=len(generated),
                final_cache_length=int(past.get_seq_length()))
