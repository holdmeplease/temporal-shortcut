"""Segment a phoneme string into words with a train-set pronunciation lexicon.

Each entry is one word and its phoneme sequence, counted on the training split.
A pronunciation that belongs to several words keeps the more frequent word.
decode() is an exact-match Viterbi over those pronunciations; decode_fuzzy()
falls back to an edit-tolerant alignment (substitution / extra / missing
phoneme at a fixed cost) when no exact parse exists.
"""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from math import log


class LexiconDecoder:
    def __init__(self, rows: list[dict]) -> None:
        pair_counts: Counter[tuple[str, tuple[str, ...]]] = Counter()
        for row in rows:
            phonemes = list(row["phonemes"])
            words = list(row["words"])
            slices = row["word_slices"]
            if len(words) != len(slices):
                raise ValueError("words and word_slices must have the same length")
            for word, (start, end) in zip(words, slices):
                pronunciation = tuple(phonemes[int(start) : int(end)])
                if pronunciation:
                    pair_counts[(str(word), pronunciation)] += 1
        best: dict[tuple[str, ...], tuple[str, int]] = {}
        for (word, pronunciation), count in pair_counts.items():
            current = best.get(pronunciation)
            if current is None or count > current[1]:
                best[pronunciation] = (word, count)
        total = sum(count for _, count in best.values())
        self.entries: dict[str, list[tuple[tuple[str, ...], str, float]]] = defaultdict(list)
        self.n_pronunciations = len(best)
        for pronunciation, (word, count) in best.items():
            self.entries[pronunciation[0]].append((pronunciation, word, log(count / total)))
        # Pronunciation trie for decode_fuzzy: parallel arrays, node 0 is root.
        self._trie_children: list[dict[str, int]] = [{}]
        self._trie_word: list[str | None] = [None]
        self._trie_logp: list[float] = [0.0]
        for entries in self.entries.values():
            for pronunciation, word, logp in entries:
                node = 0
                for phone in pronunciation:
                    nxt = self._trie_children[node].get(phone)
                    if nxt is None:
                        nxt = len(self._trie_children)
                        self._trie_children[node][phone] = nxt
                        self._trie_children.append({})
                        self._trie_word.append(None)
                        self._trie_logp.append(0.0)
                    node = nxt
                self._trie_word[node] = word
                self._trie_logp[node] = logp

    def decode(self, phonemes: list[str]) -> tuple[list[str], bool]:
        if not phonemes:
            return [], True
        if self.n_pronunciations == 0:
            return list(phonemes), False
        n = len(phonemes)
        score = [float("-inf")] * (n + 1)
        back: list[tuple[int, str] | None] = [None] * (n + 1)
        score[0] = 0.0
        for start in range(n):
            if score[start] == float("-inf"):
                continue
            for pronunciation, word, logp in self.entries.get(phonemes[start], ()):
                end = start + len(pronunciation)
                if end > n or tuple(phonemes[start:end]) != pronunciation:
                    continue
                candidate = score[start] + logp
                if candidate > score[end]:
                    score[end] = candidate
                    back[end] = (start, word)
        if back[n] is None:
            return list(phonemes), False
        words: list[str] = []
        cursor = n
        while cursor > 0:
            step = back[cursor]
            if step is None:
                return list(phonemes), False
            prev, word = step
            words.append(word)
            cursor = prev
        words.reverse()
        return words, True

    def decode_fuzzy(
        self,
        phonemes: list[str],
        sub_cost: float = 4.0,
        extra_cost: float = 6.0,
        missing_cost: float = 6.0,
        max_cost: float = 12.0,
    ) -> tuple[list[str], bool]:
        """decode() first; when no exact parse exists, tolerate small edits.

        A failed exact parse usually means one or two wrong phonemes, so words
        are re-aligned against the pronunciation trie allowing substitution of
        a lexicon phone, an extra hypothesis phone, or a missing lexicon phone,
        each at a fixed penalty. Only parses whose per-word edit penalty stays
        within max_cost are considered. Sentences that already parse exactly
        are returned unchanged, so decode_fuzzy never disagrees with decode on
        covered input.
        """
        words, covered = self.decode(phonemes)
        if covered:
            return words, True
        n = len(phonemes)
        if n == 0 or self.n_pronunciations == 0:
            return list(phonemes), False
        score = [float("-inf")] * (n + 1)
        back: list[tuple[int, str] | None] = [None] * (n + 1)
        score[0] = 0.0
        for start in range(n):
            if score[start] == float("-inf"):
                continue
            for end, cost, word, logp in self._align_from(
                phonemes, start, sub_cost, extra_cost, missing_cost, max_cost
            ):
                candidate = score[start] + logp - cost
                if candidate > score[end]:
                    score[end] = candidate
                    back[end] = (start, word)
        if back[n] is None:
            return list(phonemes), False
        words = []
        cursor = n
        while cursor > 0:
            step = back[cursor]
            if step is None:
                return list(phonemes), False
            prev, word = step
            words.append(word)
            cursor = prev
        words.reverse()
        return words, True

    def _align_from(
        self,
        phonemes: list[str],
        start: int,
        sub_cost: float,
        extra_cost: float,
        missing_cost: float,
        max_cost: float,
    ) -> list[tuple[int, float, str, float]]:
        """Cheapest alignment of every pronunciation against phonemes[start:].

        Dijkstra over (trie_node, hyp_pos) states with edit penalties. Yields
        (end, cost, word, logp) for each pronunciation fully consumed by
        phonemes[start:end], keeping costs within max_cost.
        """
        n = len(phonemes)
        heap: list[tuple[float, int, int]] = [(0.0, 0, start)]
        done: dict[tuple[int, int], float] = {}
        out: list[tuple[int, float, str, float]] = []
        while heap:
            cost, node, k = heapq.heappop(heap)
            key = (node, k)
            if key in done:
                continue
            done[key] = cost
            word = self._trie_word[node]
            # k > start guarantees the segment consumed at least one hyp phone;
            # otherwise a word eaten purely by missing-phone edges would emit a
            # zero-length segment and loop forever in the lattice backtrace.
            if word is not None and k > start:
                out.append((k, cost, word, self._trie_logp[node]))
            phone = phonemes[k] if k < n else None
            for child_phone, child in self._trie_children[node].items():
                if phone is not None:
                    step = cost if child_phone == phone else cost + sub_cost
                    if step <= max_cost:
                        heapq.heappush(heap, (step, child, k + 1))
                skip = cost + missing_cost
                if skip <= max_cost:
                    heapq.heappush(heap, (skip, child, k))
            if phone is not None:
                extra = cost + extra_cost
                if extra <= max_cost:
                    heapq.heappush(heap, (extra, node, k + 1))
        return out


def self_test() -> None:
    rows = [
        {
            "words": ["tara", "stood"],
            "phonemes": ["T", "EH", "R", "AH", "S", "T", "UH", "D"],
            "word_slices": [[0, 4], [4, 8]],
        },
        {
            "words": ["tara"],
            "phonemes": ["T", "EH", "R", "AH"],
            "word_slices": [[0, 4]],
        },
    ]
    decoder = LexiconDecoder(rows)
    words, covered = decoder.decode(["T", "EH", "R", "AH", "S", "T", "UH", "D"])
    if not covered or words != ["tara", "stood"]:
        raise AssertionError((words, covered))
    _, missing = decoder.decode(["Z"])
    if missing:
        raise AssertionError("unknown phoneme should not be covered")

    # exact parses are returned unchanged by decode_fuzzy
    words, covered = decoder.decode_fuzzy(["T", "EH", "R", "AH", "S", "T", "UH", "D"])
    if not covered or words != ["tara", "stood"]:
        raise AssertionError((words, covered))
    # substitution D -> B in stood
    words, covered = decoder.decode_fuzzy(["T", "EH", "R", "AH", "S", "T", "UH", "B"])
    if not covered or words != ["tara", "stood"]:
        raise AssertionError((words, covered))
    # missing AH in tara
    words, covered = decoder.decode_fuzzy(["T", "EH", "R", "S", "T", "UH", "D"])
    if not covered or words != ["tara", "stood"]:
        raise AssertionError((words, covered))
    # extra AA inside tara
    words, covered = decoder.decode_fuzzy(["T", "EH", "R", "AA", "AH", "S", "T", "UH", "D"])
    if not covered or words != ["tara", "stood"]:
        raise AssertionError((words, covered))
    # a lone unknown phone is too far from any pronunciation
    words, covered = decoder.decode_fuzzy(["Z"])
    if covered:
        raise AssertionError("junk should stay uncovered")
