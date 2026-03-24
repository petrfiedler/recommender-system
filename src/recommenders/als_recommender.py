import numpy as np
from implicit.als import AlternatingLeastSquares
from typing import Tuple, Optional

from .base_recommender import Recommender


class ALSRecommender(Recommender):
    """
    Alternating Least Squares (ALS) model using the `implicit` library.
    """

    def __init__(
        self,
        factors: int = 100,
        regularization: float = 0.01,
        iterations: int = 15,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.model = AlternatingLeastSquares(
            factors=factors,
            regularization=regularization,
            iterations=iterations,
            num_threads=3,
        )

    def fit(self, data: np.ndarray) -> None:
        """
        Fits the ALS model. Expects a user-item interaction matrix or appropriate input format.
        """
        self.model.fit(data.astype(np.float32))

    def predict_user(self, user_id: int, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict top n items for a given user.
        """
        confidences = self.confidence_matrix(user_id)
        # Get the indices of the top n elements
        item_ids = np.argpartition(confidences, -n)[-n:]
        # Sort these top n indices in descending order
        item_ids = item_ids[np.argsort(confidences[item_ids])[::-1]]
        
        return item_ids, confidences[item_ids]

    def confidence_matrix(self, user_id: int, item_id: Optional[int] = None) -> np.ndarray:
        """
        Computes the confidence score(s) for a given user.
        If item_id is provided, returns a single scalar-like numpy array.
        Otherwise, returns all item confidences for the user.
        """
        user_factor = self.model.user_factors[user_id]
        if item_id is None:
            return user_factor.dot(self.model.item_factors.T)
        else:
            item_factor = self.model.item_factors[item_id]
            return user_factor.dot(item_factor.T)

    def get_confidence(self, user_id: int, item_id: int) -> float:
        """
        Returns the float confidence score for a user-item pair.
        """
        return float(self.confidence_matrix(user_id, item_id))

    def evaluate_reclist(
        self,
        reclist: np.ndarray,
        start_id: int = 0,
        n: int = 25,
        return_confidences: bool = False,
        raw: bool = False,
    ) -> Tuple[np.ndarray, ...]:
        """
        Evaluates a pre-supplied recommendation list (`reclist`) and limits/reranks the top `n`.
        Vectorized implementation for significant speedup.
        """
        M, K = reclist.shape
        user_ids = np.arange(start_id, start_id + M)

        # Retrieve latent factors for relevant users and items
        U = self.model.user_factors[user_ids]            # Shape: (M, F)
        I = self.model.item_factors[reclist]             # Shape: (M, K, F)

        # Batch dot product across the latent factor dimension
        # (M, 1, F) * (M, K, F) -> (M, K, F) --sum(axis=2)--> (M, K)
        confidences = (U[:, np.newaxis, :] * I).sum(axis=-1).astype(np.float32)

        if raw:
            return confidences if not return_confidences else (confidences,)

        # Sort indices to find the top `n` items for each user
        sort_indices = np.argsort(confidences, axis=-1)[:, ::-1]
        top_indices = sort_indices[:, :n]

        row_indices = np.arange(M)[:, np.newaxis]

        recommended_items = reclist[row_indices, top_indices].astype(np.int32)
        recommended_confidences = confidences[row_indices, top_indices]

        if self.phase == 1:
            distributed_budget = self.distribute_budget_phase_1(recommended_confidences)
        else:
            raise NotImplementedError("Phase 2 budget distribution is not implemented.")

        if return_confidences:
            return recommended_items, distributed_budget, recommended_confidences

        return recommended_items, distributed_budget

    def evaluate_second(self) -> np.ndarray:
        """
        Sample method returning confidence matrix for user slice 1000:2000.
        """
        user_factors = self.model.user_factors[1000:2000, :]
        item_factors = self.model.item_factors

        return user_factors.dot(item_factors.T)
