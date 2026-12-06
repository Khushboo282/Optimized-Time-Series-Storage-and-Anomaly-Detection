import random


class _Node:
    def __init__(self, key, value, height):
        self.key = key
        self.value = value
        self.forward = [None] * height


class SkipList:
    def __init__(self, max_level=20, p=0.5, seed=None):
        if max_level < 1:
            raise ValueError("max_level must be at least 1")
        if not 0.0 < p < 1.0:
            raise ValueError("p must be strictly between 0 and 1")

        self._max_level = max_level
        self._p = p
        self._rng = random.Random(seed)
        # The head is a sentinel that has a pointer on every possible level.
        self._head = _Node(None, None, max_level)
        self._level = 1  # number of levels currently in use (>= 1)
        self._size = 0  # number of stored keys

    # Basic container behaviour
    def __len__(self):
        return self._size

    def __contains__(self, key):
        node = self._first_at_or_after(key)
        return node is not None and node.key == key

    def __iter__(self):
        node = self._head.forward[0]
        while node is not None:
            yield node.key, node.value
            node = node.forward[0]

    @property
    def height(self):
        return self._level

    # Internal helpers
    def _random_level(self):
        level = 1
        while level < self._max_level and self._rng.random() < self._p:
            level += 1
        return level

    def _first_at_or_after(self, key):
        node = self._head
        for level in range(self._level - 1, -1, -1):
            nxt = node.forward[level]
            while nxt is not None and nxt.key < key:
                node = nxt
                nxt = node.forward[level]
        return node.forward[0]

    # Public operations
    def insert(self, key, value):
        update = [self._head] * self._max_level
        node = self._head
        for level in range(self._level - 1, -1, -1):
            nxt = node.forward[level]
            while nxt is not None and nxt.key < key:
                node = nxt
                nxt = node.forward[level]
            update[level] = node

        candidate = node.forward[0]
        if candidate is not None and candidate.key == key:
            candidate.value = value  # duplicate key: overwrite
            return False

        height = self._random_level()
        if height > self._level:
            self._level = height  # new levels start at the head

        new_node = _Node(key, value, height)
        for level in range(height):  # splice into every level
            new_node.forward[level] = update[level].forward[level]
            update[level].forward[level] = new_node
        self._size += 1
        return True

    def get(self, key, default=None):
        node = self._first_at_or_after(key)
        if node is not None and node.key == key:
            return node.value
        return default

    def search(self, key):
        node = self._first_at_or_after(key)
        if node is not None and node.key == key:
            return True, node.value
        return False, None

    def range_query(self, lo, hi):
        if lo > hi:
            return []
        result = []
        node = self._first_at_or_after(lo)
        while node is not None and node.key <= hi:
            result.append((node.key, node.value))
            node = node.forward[0]
        return result

    def range_query_counted(self, lo, hi):
        comparisons = 1
        if lo > hi:
            return [], comparisons

        result = []
        node = self._head
        for level in range(self._level - 1, -1, -1):
            nxt = node.forward[level]
            while nxt is not None:
                comparisons += 1
                if nxt.key < lo:
                    node = nxt
                    nxt = node.forward[level]
                else:
                    break

        node = node.forward[0]
        while node is not None:
            comparisons += 1
            if node.key > hi:
                break
            result.append((node.key, node.value))
            node = node.forward[0]
        return result, comparisons

    # Self-check used by the tests
    def check_invariants(self):
        previous_level_keys = None
        for level in range(0, self._max_level):
            keys = []
            node = self._head.forward[level]
            while node is not None:
                keys.append(node.key)
                node = node.forward[level]

            for a, b in zip(keys, keys[1:]):
                if not a < b:
                    raise AssertionError(
                        f"level {level} is not strictly increasing: {a!r}, {b!r}"
                    )

            if level == 0:
                if len(keys) != self._size:
                    raise AssertionError(
                        f"level 0 has {len(keys)} keys but size is {self._size}"
                    )
            else:
                lower = set(previous_level_keys)
                for key in keys:
                    if key not in lower:
                        raise AssertionError(
                            f"key {key!r} on level {level} missing from level {level - 1}"
                        )

            if keys and level >= self._level:
                raise AssertionError(
                    f"level {level} is in use but height is {self._level}"
                )

            previous_level_keys = keys
            if not keys:
                break

        return True