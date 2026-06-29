"""Pure-Python sparse vector and matrix helpers."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Iterable, Iterator, Mapping


@dataclass(frozen=True)
class SparseVector:
    values: Mapping[int, float]

    def __post_init__(self) -> None:
        cleaned = {int(k): float(v) for k, v in self.values.items() if float(v) != 0.0}
        object.__setattr__(self, "values", cleaned)

    def __getitem__(self, key: int) -> float:
        return self.values.get(int(key), 0.0)

    def items(self) -> Iterator[tuple[int, float]]:
        return iter(self.values.items())

    def dot(self, other: "SparseVector") -> float:
        left, right = self.values, other.values
        if len(left) > len(right):
            left, right = right, left
        return sum(value * right.get(index, 0.0) for index, value in left.items())

    def norm(self) -> float:
        return sqrt(sum(value * value for value in self.values.values()))

    def normalized(self) -> "SparseVector":
        length = self.norm()
        if length == 0.0:
            return SparseVector({})
        return SparseVector({index: value / length for index, value in self.values.items()})

    def topk(self, k: int) -> list[tuple[int, float]]:
        if k < 0:
            raise ValueError("k must be non-negative")
        return sorted(self.values.items(), key=lambda item: abs(item[1]), reverse=True)[:k]


@dataclass(frozen=True)
class SparseMatrix:
    rows: Mapping[int, SparseVector]
    shape: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        cleaned = {int(row): vector for row, vector in self.rows.items() if vector.values}
        object.__setattr__(self, "rows", cleaned)
        if self.shape is None:
            max_row = max(cleaned.keys(), default=-1) + 1
            max_col = max((max(vector.values.keys(), default=-1) for vector in cleaned.values()), default=-1) + 1
            object.__setattr__(self, "shape", (max_row, max_col))

    @classmethod
    def from_edges(
        cls,
        edges: Iterable[tuple[int, int, float]],
        shape: tuple[int, int] | None = None,
    ) -> "SparseMatrix":
        rows: dict[int, dict[int, float]] = {}
        for row, col, value in edges:
            if value == 0.0:
                continue
            row_bucket = rows.setdefault(int(row), {})
            row_bucket[int(col)] = row_bucket.get(int(col), 0.0) + float(value)
        return cls({row: SparseVector(cols) for row, cols in rows.items()}, shape)

    def row(self, index: int) -> SparseVector:
        return self.rows.get(int(index), SparseVector({}))

    def matvec(self, vector: SparseVector) -> SparseVector:
        return SparseVector(
            {
                row: row_vector.dot(vector)
                for row, row_vector in self.rows.items()
                if row_vector.dot(vector) != 0.0
            }
        )

    def transpose(self) -> "SparseMatrix":
        edges = [
            (col, row, value)
            for row, vector in self.rows.items()
            for col, value in vector.items()
        ]
        row_count, col_count = self.shape or (0, 0)
        return SparseMatrix.from_edges(edges, shape=(col_count, row_count))

    def row_normalized(self) -> "SparseMatrix":
        return SparseMatrix(
            {row: vector.normalized() for row, vector in self.rows.items()},
            self.shape,
        )

