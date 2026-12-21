import torch
import numpy as np

class ChunkedCostEvaluator(torch.nn.Module):
    """Evaluate an existing Costable in candidate-sized micro-batches."""

    def __init__(self, cost: torch.nn.Module, candidate_chunk_size: int) -> None:
        super().__init__()
        if candidate_chunk_size < 1:
            raise ValueError('candidate_chunk_size must be positive')
        self.cost = cost
        self.candidate_chunk_size = candidate_chunk_size

    def get_cost(
        self, info_dict: dict, action_candidates: torch.Tensor
    ) -> torch.Tensor:
        num_candidates = action_candidates.shape[1]
        costs = []
        for start in range(0, num_candidates, self.candidate_chunk_size):
            stop = min(start + self.candidate_chunk_size, num_candidates)
            chunk_info = {}
            for key, value in info_dict.items():
                if (
                    isinstance(value, (torch.Tensor, np.ndarray))
                    and value.ndim >= 2
                    and value.shape[1] == num_candidates
                ):
                    chunk_info[key] = value[:, start:stop]
                else:
                    chunk_info[key] = value
            costs.append(
                self.cost.get_cost(
                    chunk_info, action_candidates[:, start:stop]
                )
            )
        return torch.cat(costs, dim=1)
