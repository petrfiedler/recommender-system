import numpy as np
from typing import Tuple

from .base_recommender import Recommender


class NCFRecommender(Recommender):
    """
    Neural Collaborative Filtering (NCF) Recommender.

    Instead of training/inferring online, this module acts as a bridge:
    it loads a pre-computed confidence matrix (generated from a dedicated
    NCF model training script) and maps it against the recommendation lists.
    """

    def __init__(self, output_matrix_file: str, **kwargs):
        super().__init__(**kwargs)
        self.output_matrix = np.load(output_matrix_file)

    def evaluate_reclist(
        self,
        reclist: np.ndarray,
        start_id: int = 0,
        n: int = 25,
        return_confidences: bool = False,
    ) -> Tuple[np.ndarray, ...]:
        """
        Evaluates the supplied recommendation list utilizing the pre-loaded NCF predictions.

        Args:
            reclist (np.ndarray): 2D array of items provided for recommendation (users x items).
            start_id (int): Starting index for the user (not directly utilized since matrix sizes match).
            n (int): Number of top items to keep.
            return_confidences (bool): Whether to include the confidences in the return tuple.

        Returns:
            Tuple either (items, distributed_budget) or (items, distributed_budget, confidences).
        """
        M, K = self.output_matrix.shape
        n_actual = min(n, K)

        # Fast partition to capture top n un-sorted items, then sort exactly those limited elements
        top_n_p = np.argpartition(self.output_matrix, -n_actual, axis=-1)[:, -n_actual:]
        
        row_indices = np.arange(M)[:, np.newaxis]
        top_n_conf = self.output_matrix[row_indices, top_n_p]
        
        # Sort the subset descending
        sort_p = np.argsort(top_n_conf, axis=-1)[:, ::-1]
        
        recommended_item_indices = top_n_p[row_indices, sort_p]
        recommended_confidences = top_n_conf[row_indices, sort_p]
        
        # Exploit the indices to fetch the true item IDs from the raw reclist
        recommended_items = reclist[row_indices, recommended_item_indices].astype(np.int32)

        if self.phase == 1:
            distributed_budget = self.distribute_budget_phase_1(recommended_confidences)
        else:
            raise NotImplementedError("Phase 2 budget distribution is not implemented.")

        if return_confidences:
            return recommended_items, distributed_budget, recommended_confidences

        return recommended_items, distributed_budget
