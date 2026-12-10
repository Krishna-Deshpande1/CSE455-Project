"""
Constrained decoding over a fixed label set, for turning a counting-regression
eval into a classification eval.

Two things live here:

  1. AllowedSequenceTrie + TrieLogitsProcessor
     A prefix tree over the tokenizations of the legal answers.  At every
     forward pass the processor sets the logit of every token that cannot
     continue a legal answer to -inf, so generate() can only ever emit one
     of the allowed strings (followed by EOS).

  2. score_label_set()
     The actual classification read-out: walks the same tree with the KV
     cache and returns an exact log P(label | prompt, image) for every label,
     renormalised over the label set.  Use this when you want argmax /
     probabilities / calibration, not just a constrained sample.

Both are model-agnostic (work for any decoder-only / VLM in transformers).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence, Tuple

import torch
from transformers import LogitsProcessor, LogitsProcessorList


# --------------------------------------------------------------------------- #
# 1. the tree
# --------------------------------------------------------------------------- #
@dataclass
class _Node:
    children: Dict[int, "_Node"] = field(default_factory=dict)
    is_end: bool = False
    labels: set = field(default_factory=set)   # labels terminating here


class AllowedSequenceTrie:
    """Prefix tree over token-id sequences of the legal answer strings."""

    def __init__(self, sequences: Iterable[Tuple[Sequence[int], str]]):
        self.root = _Node()
        self.n_seqs = 0
        for ids, label in sequences:
            ids = tuple(int(i) for i in ids)
            if not ids:
                continue
            node = self.root
            for t in ids:
                node = node.children.setdefault(t, _Node())
            node.is_end = True
            node.labels.add(label)
            self.n_seqs += 1

    # -- lookup ----------------------------------------------------------- #
    def walk(self, tokens: Sequence[int]) -> _Node | None:
        """Node reached by `tokens`, or None if that prefix is not legal."""
        node = self.root
        for t in tokens:
            node = node.children.get(int(t))
            if node is None:
                return None
        return node

    def allowed_next(self, tokens: Sequence[int]) -> List[int]:
        node = self.walk(tokens)
        return [] if node is None else list(node.children.keys())

    def is_complete(self, tokens: Sequence[int]) -> bool:
        node = self.walk(tokens)
        return node is not None and node.is_end

    def __len__(self) -> int:
        return self.n_seqs


def build_label_trie(
    tokenizer,
    labels: Sequence[int | str],
    prefix_variants: Sequence[str] = ("", " "),
    suffix_variants: Sequence[str] = ("", "."),
) -> Tuple[AllowedSequenceTrie, Dict[str, List[Tuple[int, ...]]]]:
    """
    Build the trie for `labels`.

    Every (prefix, label, suffix) surface form is a separate path in the tree,
    all tagged with the same label, so "7", " 7", "7." and " 7." are four
    routes to the class 7.

    `prefix_variants` matters more than it looks: most BPE tokenizers encode
    "7" and " 7" as different tokens, and whether the model wants to emit the
    leading space depends on how the chat template ends.  Including both means
    you never silently forbid the branch the model actually wanted.

    `suffix_variants` is the same argument for trailing punctuation: an
    instruct-tuned model often wants to close a short answer with a period,
    and forbidding it forces the model off its preferred surface form for a
    reason that has nothing to do with the count.  In score_label_set the
    variants are logsumexp'd, so allowing "." marginalises over the
    punctuation rather than splitting probability mass across it.

    Returns (trie, {label_str: [token_id_tuple, ...]}).
    """
    variants: Dict[str, List[Tuple[int, ...]]] = {}
    seqs: List[Tuple[Tuple[int, ...], str]] = []
    for lab in labels:
        lab = str(lab)
        seen = set()
        for pre in prefix_variants:
            for suf in suffix_variants:
                ids = tuple(
                    tokenizer(pre + lab + suf, add_special_tokens=False)["input_ids"]
                )
                if not ids or ids in seen:
                    continue
                seen.add(ids)
                seqs.append((ids, lab))
        variants[lab] = sorted(seen)
    return AllowedSequenceTrie(seqs), variants


# --------------------------------------------------------------------------- #
# 2. the logits processor
# --------------------------------------------------------------------------- #
class TrieLogitsProcessor(LogitsProcessor):
    """
    Zero out (-inf) every token that cannot continue a legal answer.

    Stateless w.r.t. decoding strategy: the allowed set is recomputed from
    `input_ids` on every call, so this is correct under greedy, sampling and
    beam search (where rows get reordered between steps) alike.
    """

    def __init__(
        self,
        trie: AllowedSequenceTrie,
        prompt_len: int,
        eos_token_id: int | Sequence[int],
        allow_eos_only_at_end: bool = True,
    ):
        self.trie = trie
        self.prompt_len = int(prompt_len)
        self.eos_ids = (
            [int(eos_token_id)]
            if isinstance(eos_token_id, int)
            else [int(e) for e in eos_token_id]
        )
        self.allow_eos_only_at_end = allow_eos_only_at_end

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        mask = torch.zeros_like(scores, dtype=torch.bool)

        for row in range(input_ids.shape[0]):
            generated = input_ids[row, self.prompt_len:].tolist()
            # strip a trailing EOS so a finished row stays valid
            generated = [t for t in generated if t not in self.eos_ids]

            node = self.trie.walk(generated)
            if node is None:
                # off-tree (shouldn't happen) -> let it stop rather than hang
                mask[row, self.eos_ids] = True
                continue

            for t in node.children:
                mask[row, t] = True
            if node.is_end or not self.allow_eos_only_at_end:
                mask[row, self.eos_ids] = True
            if not mask[row].any():
                mask[row, self.eos_ids] = True

        return scores.masked_fill(~mask, float("-inf"))


def make_processor(trie, prompt_len, tokenizer=None, model=None, eos_token_id=None):
    """Convenience wrapper -> LogitsProcessorList ready for generate()."""
    if eos_token_id is None:
        eos_token_id = (
            getattr(getattr(model, "generation_config", None), "eos_token_id", None)
            or getattr(tokenizer, "eos_token_id", None)
        )
    if eos_token_id is None:
        raise ValueError("could not resolve eos_token_id; pass it explicitly")
    return LogitsProcessorList(
        [TrieLogitsProcessor(trie, prompt_len, eos_token_id)]
    )


# --------------------------------------------------------------------------- #
# transformers 4.x / 5.x cache-kwarg compatibility
# --------------------------------------------------------------------------- #
import inspect as _inspect


def _cache_kwarg(model) -> str:
    """transformers<5 wants past_key_values=, >=5 wants cache=."""
    try:
        params = _inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return "past_key_values"
    return "cache" if "cache" in params and "past_key_values" not in params else "past_key_values"


def _get_cache(out):
    for attr in ("cache", "past_key_values"):
        c = getattr(out, attr, None)
        if c is not None:
            return c
    return None


# --------------------------------------------------------------------------- #
# 3. exact per-label probabilities (the classification read-out)
# --------------------------------------------------------------------------- #
@torch.inference_mode()
def score_label_set(
    model,
    inputs: dict,
    trie: AllowedSequenceTrie,
    eos_token_id: int,
    include_eos: bool = True,
) -> Dict[str, float]:
    """
    Exact log P(label | prompt) for every label in the trie.

    Walks the tree depth-first, reusing the prompt's KV cache, so the cost is
    one full forward over the prompt plus one single-token forward per internal
    tree node (~a dozen), instead of one full forward per label.

    `include_eos` adds log P(EOS | prompt, label), which makes labels with
    different tokenizations comparable (a 1-token label is not favoured over a
    2-token one just for being shorter).

    Returns {label: logprob}.  Several tokenizations of the same label are
    combined with logsumexp, as they should be.
    """
    ck = _cache_kwarg(model)
    out = model(**inputs, use_cache=True)
    logp = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
    base_cache = _get_cache(out)
    prompt_len = inputs["input_ids"].shape[1]

    per_seq: Dict[str, List[float]] = {}

    def descend(node, cache, next_logp, acc_lp, depth):
        for tok, child in node.children.items():
            lp = acc_lp + next_logp[tok].item()

            need_forward = bool(child.children) or (child.is_end and include_eos)
            child_logp = None
            if need_forward:
                cache_copy = copy.deepcopy(cache)
                step = model(
                    input_ids=torch.tensor([[tok]], device=inputs["input_ids"].device),
                    attention_mask=torch.ones(
                        1, prompt_len + depth + 1,
                        dtype=torch.long, device=inputs["input_ids"].device,
                    ),
                    use_cache=True,
                    **{ck: cache_copy},
                )
                child_logp = torch.log_softmax(step.logits[0, -1].float(), dim=-1)

            if child.is_end:
                total = lp + (child_logp[eos_token_id].item() if include_eos else 0.0)
                for lab in child.labels:
                    per_seq.setdefault(lab, []).append(total)

            if child.children:
                descend(child, _get_cache(step), child_logp, lp, depth + 1)

    descend(trie.root, base_cache, logp, 0.0, 0)

    return {
        lab: torch.logsumexp(torch.tensor(v), dim=0).item()
        for lab, v in per_seq.items()
    }


def normalise(logprobs: Dict[str, float]) -> Dict[str, float]:
    """Renormalise over the label set -> proper classification distribution."""
    keys = list(logprobs)
    z = torch.logsumexp(torch.tensor([logprobs[k] for k in keys]), dim=0).item()
    return {k: math.exp(logprobs[k] - z) for k in keys}


# --------------------------------------------------------------------------- #
# 4. parsing a constrained generation back to an int
# --------------------------------------------------------------------------- #
_LABEL_RE = __import__("re").compile(r"-?\d+")


def parse_label(raw: str) -> int | None:
    """
    Pull the integer out of a constrained generation.

    With suffix_variants the raw string can be "7", " 7", "7." or " 7.", so
    int(raw.strip()) is no longer safe.
    """
    m = _LABEL_RE.search(raw)
    return int(m.group()) if m else None