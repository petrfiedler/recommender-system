import os
import numpy as np
from typing import Tuple, Union


class Recommender:
    """
    Base class for all recommender models. Defines the interface for fitting
    models, predicting user preferences, and evaluating recommendation lists.
    """

    def __init__(self, phase: int = 1):
        self.phase = phase

    def fit(self, data: np.ndarray) -> None:
        """
        Train the recommendation model on the provided data.
        
        Args:
            data (np.ndarray): Interaction matrix or formatted training data.
        """
        raise NotImplementedError("Subclasses must implement the fit method.")

    def predict_user(self, user_id: int, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict top `n` item IDs and their confidence scores for a given user.
        
        Args:
            user_id (int): The ID of the user.
            n (int): The number of items to recommend.
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: Predicted item IDs and their confidence scores.
        """
        raise NotImplementedError("Subclasses must implement the predict_user method.")

    def get_confidence(self, user_id: int, item_id: int) -> float:
        """
        Get the predicted confidence score for a specific user-item pair.
        
        Args:
            user_id (int): The ID of the user.
            item_id (int): The ID of the item.
            
        Returns:
            float: The confidence score.
        """
        raise NotImplementedError("Subclasses must implement the get_confidence method.")

    def evaluate_reclist(
        self,
        reclist: np.ndarray,
        start_id: Union[int, np.ndarray] = 0,
        n: int = 25,
        return_confidences: bool = False,
    ) -> Tuple[np.ndarray, ...]:
        """
        Evaluate a given recommendation list by selecting the top `n` items and
        distributing the recommendation budget.
        
        Args:
            reclist (np.ndarray): Pre-supplied recommendation list.
            start_id (Union[int, np.ndarray]): Starting user ID index.
            n (int): Number of top items to select and evaluate.
            return_confidences (bool): Whether to include confidences in the return value.
            
        Returns:
            Tuple containing recommended items, distributed budgets, and optionally confidences.
        """
        raise NotImplementedError("Subclasses must implement the evaluate_reclist method.")

    def distribute_budget_phase_1(
        self,
        recommended_confidences: np.ndarray,
        budget_per_user: int = 25,
        strategy: str = "power",
        alpha: float = 3.0,
    ) -> np.ndarray:
        """
        Distribute a fixed budget across recommended items based on their confidence scores.
        Optimized vectorized approach for budget assignment.
        
        Args:
            recommended_confidences (np.ndarray): 2D array of confidences (users x items).
            budget_per_user (int): Total budget to distribute per user.
            strategy (str): Strategy to use for distribution (e.g., "power").
            alpha (float): Power parameter if strategy is "power".
            
        Returns:
            np.ndarray: 2D array of allocated budgets (users x items).
        """
        distributed_budget = np.zeros_like(recommended_confidences, dtype=np.int32)
        confidences = recommended_confidences.copy()

        if strategy == "power":
            confidences = np.power(confidences, alpha)

        for i in range(confidences.shape[0]):
            user_confs = confidences[i]
            
            min_conf = user_confs.min()
            if min_conf < 0:
                user_confs -= min_conf
                
            conf_sum = user_confs.sum()
            if conf_sum == 0:
                # Fallback if all confidences are identical/zero
                distributed_budget[i] = budget_per_user // len(user_confs)
                distributed_budget[i][:budget_per_user % len(user_confs)] += 1
                continue
                
            user_confs = user_confs / conf_sum
            
            float_dist = user_confs * budget_per_user
            floored_dist = np.floor(float_dist).astype(np.int32)
            remainder = budget_per_user - floored_dist.sum()

            if remainder > 0:
                # Sort by the fractional part to distribute the remainder
                fractional_parts = float_dist - floored_dist
                rem_indices = np.argsort(fractional_parts)[-remainder:]
                floored_dist[rem_indices] += 1

            distributed_budget[i] = floored_dist

            # Prevent all items from having the exact same budget if possible
            if len(np.unique(distributed_budget[i])) == 1 and len(distributed_budget[i]) > 1:
                distributed_budget[i][0] += 1
                distributed_budget[i][-1] -= 1

        return distributed_budget

    def write_to_file(
        self,
        filename: str,
        recommended_items: np.ndarray,
        distributed_budget: np.ndarray,
    ) -> None:
        """
        Write recommended items and their allocated budgets to a CSV-style output file.
        
        Args:
            filename (str): The output file path.
            recommended_items (np.ndarray): 2D array of recommended items (users x items).
            distributed_budget (np.ndarray): 2D array of allocated budgets (users x items).
        """
        parent = os.path.dirname(filename)
        if parent:
            os.makedirs(parent, exist_ok=True)
            
        with open(filename, "w") as f:
            for items, budgets in zip(recommended_items, distributed_budget):
                # Interleave items and budgets: [item1, budget1, item2, budget2, ...]
                interleaved = np.empty(items.size + budgets.size, dtype=items.dtype)
                interleaved[0::2] = items
                interleaved[1::2] = budgets
                f.write(",".join(map(str, interleaved)) + "\n")

    def evaluate_and_write_to_file(
        self, 
        reclist: np.ndarray, 
        filename: str, 
        start_id: int = 0, 
        n: int = 25
    ) -> None:
        """
        Evaluate a dataset and immediately flush the recommendation budget pairs to disk.
        
        Args:
            reclist (np.ndarray): Pre-supplied recommendation list.
            filename (str): Output file path.
            start_id (int): Starting user ID index.
            n (int): Number of top items to process.
        """
        recommended_items, distributed_budget = self.evaluate_reclist(
            reclist, start_id=start_id, n=n
        )
        self.write_to_file(filename, recommended_items, distributed_budget)
