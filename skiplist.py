import random


class Node:
    def __init__(self, key, value, height):
        self.key = key
        self.value = value
        # forward[i] points to the next node at level i
        self.forward = [None] * height


class SkipList:
    def __init__(self, max_level=20, p=0.5, seed=None):
        if max_level < 1:
            raise ValueError("max_level must be at least 1")
        if not 0.0 < p < 1.0:
            raise ValueError("p must be between 0 and 1")

        self._max_level = max_level
        self._p = p
        self._rng = random.Random(seed)

        # dummy head node spanning all possible levels
        self._head = Node(None, None, max_level)
        self._level = 1
        self._size = 0

    def __len__(self):
        return self._size

    def __contains__(self, key):
        node = self._find_first_ge(key)
        return node is not None and node.key == key

    def __iter__(self):
        items = []
        node = self._head.forward[0]

        while node is not None:
            items.append((node.key, node.value))
            node = node.forward[0]

        return iter(items)

    @property
    def height(self):
        return self._level

    def _random_level(self):
        level = 1
        while level < self._max_level and self._rng.random() < self._p:
            level += 1
        return level

    def _find_first_ge(self, key):
        # start from top lane and drop down whenever next key >= target
        node = self._head
        for level in range(self._level - 1, -1, -1):
            while node.forward[level] is not None and node.forward[level].key < key:
                node = node.forward[level]
        return node.forward[0]

    def insert(self, key, value):
        update = [self._head] * self._max_level
        node = self._head

        for level in range(self._level - 1, -1, -1):
            while node.forward[level] is not None and node.forward[level].key < key:
                node = node.forward[level]
            update[level] = node

        # if key already exists, just update its value
        existing = node.forward[0]
        if existing is not None and existing.key == key:
            existing.value = value
            return False

        height = self._random_level()
        if height > self._level:
            self._level = height

        new_node = Node(key, value, height)
        for level in range(height):
            new_node.forward[level] = update[level].forward[level]
            update[level].forward[level] = new_node

        self._size += 1
        return True

    def get(self, key, default=None):
        node = self._find_first_ge(key)
        if node is not None and node.key == key:
            return node.value
        return default

    def search(self, key):
        node = self._find_first_ge(key)
        if node is not None and node.key == key:
            return True, node.value
        return False, None

    def range_query(self, lo, hi):
        if lo > hi:
            return []

        result = []
        node = self._find_first_ge(lo)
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

    def check_invariants(self):
        # verify each level is sorted and is a subset of the level below
        prev_keys = None
        for level in range(self._max_level):
            keys = []
            node = self._head.forward[level]
            while node is not None:
                keys.append(node.key)
                node = node.forward[level]

            for i in range(len(keys) - 1):
                if not keys[i] < keys[i + 1]:
                    raise AssertionError(f"level {level} is not sorted: {keys[i]!r}, {keys[i + 1]!r}")

            if level == 0:
                if len(keys) != self._size:
                    raise AssertionError(f"level 0 has {len(keys)} keys, expected {self._size}")
            else:
                lower = set(prev_keys)
                for key in keys:
                    if key not in lower:
                        raise AssertionError(f"key {key!r} on level {level} missing from level {level - 1}")

            if keys and level >= self._level:
                raise AssertionError(f"level {level} has nodes but height is {self._level}")

            prev_keys = keys
            if not keys:
                break

        return True
