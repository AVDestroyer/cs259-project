"""PEKO and PEKU netlist construction in ChipDiffusion's synthetic format.

PEKO: Chang, Cong, Xie, ASP-DAC 2003, Section 2.2.
PEKU: Cong, Romesis, Xie, ISPD 2003, Section 3.2.2.
"""

import math
import random
from collections import Counter


def minimum_hpwl(degree):
    """Minimum unit-grid HPWL of a degree-pin net with distinct cells."""
    width = math.ceil(math.sqrt(degree))
    height = math.ceil(degree / width)
    return width + height - 2


def hpwl(cells, columns):
    xs = [cell % columns for cell in cells]
    ys = [cell // columns for cell in cells]
    return max(xs) - min(xs) + max(ys) - min(ys)


class PekoGenerator:
    def __init__(self, num_cells, net_degree_counts, alpha=0.0):
        self.num_cells = int(num_cells)
        self.net_degree_counts = {int(k): int(v) for k, v in net_degree_counts.items()}
        self.alpha = float(alpha)
        if self.num_cells < 2:
            raise ValueError("num_cells must be at least 2")
        if not 0 <= self.alpha <= 1:
            raise ValueError("alpha must lie in [0, 1]")
        if not self.net_degree_counts:
            raise ValueError("net_degree_counts must contain at least one net degree")
        if any(k < 2 or k > self.num_cells or v < 0 for k, v in self.net_degree_counts.items()):
            raise ValueError("each degree must be in [2, num_cells] and each count nonnegative")
        if not any(self.net_degree_counts.values()):
            raise ValueError("net_degree_counts must request at least one net")
        self._box_cache = {}
        # For an incomplete final row, transposing the near-square grid can
        # make an otherwise impossible minimum-HPWL box available (p=10,k=9).
        for columns in (math.ceil(math.sqrt(self.num_cells)),
                        math.floor(math.sqrt(self.num_cells))):
            self.columns = columns
            self.rows = math.ceil(self.num_cells / columns)
            self._box_cache = {}
            if all(any(boxes for boxes in self._boxes_for_degree(k))
                   for k, count in self.net_degree_counts.items() if count):
                break
        else:
            raise ValueError("no near-square grid supports every requested net degree")

    def _boxes_for_degree(self, degree):
        if degree in self._box_cache:
            return self._box_cache[degree]
        width = math.ceil(math.sqrt(degree))
        height = math.ceil(degree / width)
        boxes_by_cell = [[] for _ in range(self.num_cells)]
        for w, h in {(width, height), (height, width)}:
            if w > self.columns or h > self.rows:
                continue
            for y0 in range(self.rows - h + 1):
                for x0 in range(self.columns - w + 1):
                    box = tuple(cell for dy in range(h) for dx in range(w)
                                if (cell := (y0 + dy) * self.columns + x0 + dx) < self.num_cells)
                    if len(box) >= degree:
                        for cell in box:
                            boxes_by_cell[cell].append(box)
        self._box_cache[degree] = boxes_by_cell
        return boxes_by_cell

    def _local_net(self, degree, incident_counts, rng):
        # The paper chooses a least-connected module, then a bounding box of
        # ceil(sqrt(k)) by ceil(k / ceil(sqrt(k))) cells containing that module.
        boxes_by_cell = self._boxes_for_degree(degree)
        feasible = [cell for cell, boxes in enumerate(boxes_by_cell) if boxes]
        if not feasible:
            raise ValueError(f"no minimum-HPWL box fits degree {degree} and {self.num_cells} cells")
        least = min(incident_counts[cell] for cell in feasible)
        root = rng.choice([cell for cell in feasible if incident_counts[cell] == least])
        box = rng.choice(boxes_by_cell[root])
        cells = [root] + rng.sample([cell for cell in box if cell != root], degree - 1)
        if hpwl(cells, self.columns) != minimum_hpwl(degree):
            raise AssertionError("local net does not achieve minimum HPWL")
        return cells

    def _random_net(self, degree, rng):
        # Section 3.2.2 says to connect k randomly selected modules. On a
        # small grid such a net may coincidentally have minimum HPWL.
        return rng.sample(range(self.num_cells), degree)

    def build(self, rng):
        """Return nets (cell-index lists) and the PEKO/PEKU HPWL bound."""
        incident_counts = [0] * self.num_cells
        nets = []
        bound = 0
        random_count_total = 0
        for degree in sorted(self.net_degree_counts, reverse=True):
            count = self.net_degree_counts[degree]
            random_count = math.floor(self.alpha * count + 0.5)
            # PEKO places local nets in descending degree order. PEKU replaces
            # alpha*d_k of each degree with randomly connected nets.
            for _ in range(count - random_count):
                cells = self._local_net(degree, incident_counts, rng)
                nets.append(cells)
                bound += minimum_hpwl(degree)
                for cell in cells:
                    incident_counts[cell] += 1
            for _ in range(random_count):
                cells = self._random_net(degree, rng)
                nets.append(cells)
                bound += hpwl(cells, self.columns)
                random_count_total += 1
                for cell in cells:
                    incident_counts[cell] += 1
        assert Counter(map(len, nets)) == Counter({k: v for k, v in self.net_degree_counts.items() if v})
        return nets, bound, random_count_total

    def sample(self, seed):
        """Return (center positions, torch_geometric Data), as data-gen does."""
        import torch
        from torch_geometric.data import Data

        nets, bound, random_count = self.build(random.Random(seed))
        side = 2.0 / max(self.columns, self.rows)
        x0 = -self.columns * side / 2 + side / 2
        y0 = -self.rows * side / 2 + side / 2
        positions = torch.tensor(
            [[x0 + (cell % self.columns) * side,
              y0 + (cell // self.columns) * side]
             for cell in range(self.num_cells)], dtype=torch.float32
        )
        sizes = torch.full((self.num_cells, 2), side, dtype=torch.float32)

        forward = []
        pin_ids = []
        next_pin_id = 0
        for cells in nets:
            source_id = next_pin_id
            next_pin_id += 1
            for sink in cells[1:]:
                forward.append((cells[0], sink))
                pin_ids.append((source_id, next_pin_id))
                next_pin_id += 1
        reverse = [(v, u) for u, v in forward]
        all_edges = forward + reverse
        all_pin_ids = pin_ids + [(v, u) for u, v in pin_ids]
        edge_index = torch.tensor(all_edges, dtype=torch.long).T.contiguous()
        edge_attr = torch.zeros((len(all_edges), 4), dtype=torch.float32)
        data = Data(
            x=sizes,
            edge_index=edge_index,
            edge_attr=edge_attr,
            edge_pin_id=torch.tensor(all_pin_ids, dtype=torch.long),
            is_ports=torch.zeros(self.num_cells, dtype=torch.bool),
        )
        # Optional reference values; the training loader leaves these fields alone.
        data.reference_hpwl = bound * side
        data.num_random_nets = random_count
        return positions, data
