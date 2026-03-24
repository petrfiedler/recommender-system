import os
import time
import numpy as np
from typing import Literal, Tuple, Optional


class Distributor:
    """
    Distributes recommendation budgets across selected items and handles formatting
    of ultimate output sequences.
    """

    def __init__(
        self,
        method: Literal["proportional", "exponential", "extreme"] = "exponential",
        no_ones: bool = True,
        alpha: float = 3.0,
        budget_per_user: int = 25,
    ):
        self.method = method
        self.no_ones = no_ones
        self.alpha = alpha
        self.budget_per_user = budget_per_user

    def distribute(self, recommended_confidences: np.ndarray) -> np.ndarray:
        """
        Distributes the budget of `budget_per_user` over the given items based on their
        confidence scores.
        
        Args:
            recommended_confidences (np.ndarray): 2D array of confidences (users x items).
            
        Returns:
            np.ndarray: 2D array of assigned budgets (users x items) formatted as integers.
        """
        distributed_budget = np.zeros_like(recommended_confidences, dtype=np.int32)

        if self.method == "extreme":
            distributed_budget[:, 0] = self.budget_per_user
            return distributed_budget

        confidences = recommended_confidences.copy()
        if self.method == "exponential":
            confidences = np.power(confidences, self.alpha)

        for i, user_confidences in enumerate(confidences):
            min_confidence = user_confidences.min()
            if min_confidence < 0:
                user_confidences -= min_confidence
                
            conf_sum = user_confidences.sum()
            if conf_sum == 0:
                # Distribution fallback if all zero
                distributed_budget[i] = self.budget_per_user // len(user_confidences)
                distributed_budget[i][:self.budget_per_user % len(user_confidences)] += 1
                continue
                
            user_confidences = user_confidences / conf_sum
            float_distribution = user_confidences * self.budget_per_user
            floored_distribution = np.floor(float_distribution).astype(np.int32)
            remainder = self.budget_per_user - floored_distribution.sum()

            if remainder > 0:
                fractional_parts = float_distribution - floored_distribution
                remainder_indices = np.argsort(fractional_parts)[-remainder:]
                floored_distribution[remainder_indices] += 1

            distributed_budget[i] = floored_distribution

            # Try to avoid a situation where all elements receive the exact same budget
            if len(np.unique(distributed_budget[i])) == 1 and len(distributed_budget[i]) > 1:
                distributed_budget[i][0] += 1
                distributed_budget[i][-1] -= 1

        if self.no_ones:
            for i in range(len(distributed_budget)):
                user_budget = distributed_budget[i]
                taker_index = 0
                for j in range(len(user_budget) - 1, 0, -1):
                    if user_budget[j] == 1:
                        if taker_index == j:
                            taker_index = 0
                        user_budget[taker_index] += 1
                        taker_index += 1
                        user_budget[j] -= 1

        return distributed_budget

    def distribute_second_phase(
        self,
        recommended_confidences: np.ndarray,
        threshold: float = 0.0,
        method: str = "all",
    ) -> np.ndarray:
        """
        Distributes a fixed global budget in phase 2 evaluation.
        
        Args:
            recommended_confidences (np.ndarray): 2D array of confidence scores.
            threshold (float): Only recommend items above this confidence threshold.
            method (str): "all" to distribute equally across thresholded items, or "top".
            
        Returns:
            np.ndarray: 2D array of allocated budgets.
        """
        total_budget = 25_000
        max_budget_per_user = 50
        distributed_budget = np.zeros_like(recommended_confidences, dtype=np.int32)

        mask = recommended_confidences >= threshold

        if method == "all":
            users_rec = np.count_nonzero(np.sum(mask, axis=1))
            print("number of users to recomend something to:", users_rec)
            
            if users_rec == 0:
                return distributed_budget

            budget_per_user = total_budget // users_rec
            budget_per_user = min(max_budget_per_user, budget_per_user)
            print("budget per user:", budget_per_user)

            remaining_budget = total_budget - budget_per_user * users_rec
            if budget_per_user == max_budget_per_user:
                remaining_budget = 0
            print("remaining budget:", remaining_budget)

            for i in range(len(recommended_confidences)):
                n_recommended = np.sum(mask[i])
                if n_recommended == 0:
                    continue

                user_budget = budget_per_user
                if remaining_budget > 0:
                    user_budget += 1
                base_budget = user_budget // n_recommended
                remainder = user_budget % n_recommended
                
                distributed_budget[i][:n_recommended] = base_budget
                distributed_budget[i][:remainder] += 1

        elif method == "top":
            users = np.sum(mask, axis=1).nonzero()[0]
            users_rec = len(users)
            print("number of users to recomend something to:", users_rec)
            
            if users_rec > 0:
                budget_per_user = total_budget // users_rec
                budget_per_user = min(max_budget_per_user, budget_per_user)
                print("budget per user:", budget_per_user)
                distributed_budget[users, 0] = budget_per_user

        else:
            raise ValueError(f"Invalid method: {method}")

        return distributed_budget

    def get_top_n(
        self, recommended_confidences: np.ndarray, reclist: np.ndarray, n: int = 25
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Takes raw confidences corresponding to a provided `reclist` and selects the top `n` 
        items per user. Uses fast numpy vectorization.
        
        Args:
            recommended_confidences (np.ndarray): Target confidence scores (users x reclist_len).
            reclist (np.ndarray): The initial provided recommendation list IDs.
            n (int): Number of top items to keep.
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: The Top N confidences and Top N item IDs.
        """
        # Vectorized sort descending along the item dimension
        sort_indices = np.argsort(recommended_confidences, axis=-1)[:, ::-1]
        top_indices = sort_indices[:, :n]

        row_indices = np.arange(reclist.shape[0])[:, np.newaxis]
        
        recommended_items = reclist[row_indices, top_indices].astype(np.int32)
        top_n_confidences = recommended_confidences[row_indices, top_indices]

        return top_n_confidences, recommended_items

    def get_top_n_no_reclist(
        self, recommended_confidences: np.ndarray, n: int = 25
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns the top `n` recommendations when the items are implicitly enumerated 
        (e.g., indices of the array represent the item IDs).
        
        Args:
            recommended_confidences (np.ndarray): Full prediction array (users x global_items).
            n (int): Number of top items to keep.
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: The Top N confidences and Top N item IDs.
        """
        M, K = recommended_confidences.shape
        n = min(n, K)
        
        # Partition to quickly find top n (unordered)
        top_n_p= np.argpartition(recommended_confidences, -n, axis=-1)[:, -n:]
        
        # Get the confidences of these top n
        row_indices = np.arange(M)[:, np.newaxis]
        top_n_conf = recommended_confidences[row_indices, top_n_p]
        
        # Sort them in descending order
        sort_p = np.argsort(top_n_conf, axis=-1)[:, ::-1]
        
        recommended_items = top_n_p[row_indices, sort_p].astype(np.int32)
        top_n_confidences = top_n_conf[row_indices, sort_p]

        return top_n_confidences, recommended_items

    def write_to_file(
        self,
        recommended_items: np.ndarray,
        distributed_budget: np.ndarray,
        filename: Optional[str] = None,
    ) -> None:
        """
        Interleaves recommended items and their distributed budgets, writing them to a CSV file.
        
        Args:
            recommended_items (np.ndarray): The top N recommended items per user.
            distributed_budget (np.ndarray): The budget allocation matching items.
            filename (str, optional): Target file path. Defaults to a timestamped file.
        """
        if filename is None:
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            filename = f"artifacts/submissions/submission_{timestamp}.csv"

        parent = os.path.dirname(filename)
        if parent:
            os.makedirs(parent, exist_ok=True)

        with open(filename, "w") as f:
            for items, budgets in zip(recommended_items, distributed_budget):
                interleaved = np.empty(items.size + budgets.size, dtype=items.dtype)
                interleaved[0::2] = items
                interleaved[1::2] = budgets
                f.write(",".join(map(str, interleaved)) + "\n")

