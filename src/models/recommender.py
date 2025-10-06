"""
Recommendation Engine for the Nexus AI Marketing Platform
Implements various recommendation algorithms and hybrid approaches
"""

import os
import pickle
import logging
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional, Tuple, Union
from datetime import datetime
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers

from src.config import settings
from src.data.feature_store import FeatureStore
from src.utils.cache import cache_result

logger = logging.getLogger(__name__)

class RecommendationEngine:
    """
    Recommendation engine that provides personalized product recommendations
    using various algorithms including collaborative filtering, content-based,
    and hybrid approaches.
    """
    
    def __init__(self):
        """Initialize the recommendation engine"""
        self.feature_store = FeatureStore()
        self.model_dir = os.path.join(settings.MODEL_DIR, "recommender")
        os.makedirs(self.model_dir, exist_ok=True)
        
        # Load or initialize models
        self.models = {}
        self.item_features = None
        self.user_item_matrix = None
        self.item_similarity_matrix = None
        self.user_factors = None
        self.item_factors = None
        
        # Load models if they exist
        self._load_models()
    
    def _load_models(self):
        """Load pre-trained recommendation models"""
        try:
            # Load item features
            item_features_path = os.path.join(self.model_dir, "item_features.pkl")
            if os.path.exists(item_features_path):
                with open(item_features_path, "rb") as f:
                    self.item_features = pickle.load(f)
                logger.info("Loaded item features")
            
            # Load user-item matrix
            user_item_path = os.path.join(self.model_dir, "user_item_matrix.npz")
            if os.path.exists(user_item_path):
                self.user_item_matrix = csr_matrix(np.load(user_item_path, allow_pickle=True)["matrix"])
                logger.info("Loaded user-item matrix")
            
            # Load item similarity matrix
            item_sim_path = os.path.join(self.model_dir, "item_similarity.npz")
            if os.path.exists(item_sim_path):
                self.item_similarity_matrix = np.load(item_sim_path)["matrix"]
                logger.info("Loaded item similarity matrix")
            
            # Load matrix factorization model
            mf_path = os.path.join(self.model_dir, "matrix_factorization")
            if os.path.exists(mf_path + "_user_factors.npy") and os.path.exists(mf_path + "_item_factors.npy"):
                self.user_factors = np.load(mf_path + "_user_factors.npy")
                self.item_factors = np.load(mf_path + "_item_factors.npy")
                logger.info("Loaded matrix factorization model")
            
            # Load neural network model
            nn_path = os.path.join(self.model_dir, "neural_recommender")
            if os.path.exists(nn_path):
                self.models["neural"] = tf.keras.models.load_model(nn_path)
                logger.info("Loaded neural recommendation model")
            
        except Exception as e:
            logger.error(f"Error loading recommendation models: {e}")
            # Continue with initialization even if loading fails
    
    @cache_result(ttl=3600)  # Cache for 1 hour
    def get_recommendations(
        self, 
        user_id: str, 
        limit: int = 10, 
        context: Optional[Dict[str, Any]] = None,
        algorithm: str = "hybrid"
    ) -> List[Dict[str, Any]]:
        """
        Get personalized recommendations for a user
        
        Args:
            user_id: User identifier
            limit: Maximum number of recommendations to return
            context: Contextual information (page, time, device, etc.)
            algorithm: Recommendation algorithm to use
            
        Returns:
            List of recommended items with scores and metadata
        """
        if algorithm not in ["collaborative", "content", "popularity", "neural", "hybrid"]:
            algorithm = "hybrid"  # Default to hybrid if invalid algorithm specified
        
        try:
            if algorithm == "collaborative":
                recommendations = self._collaborative_filtering(user_id, limit)
            elif algorithm == "content":
                recommendations = self._content_based(user_id, limit)
            elif algorithm == "popularity":
                recommendations = self._popularity_based(limit, context)
            elif algorithm == "neural":
                recommendations = self._neural_recommendations(user_id, limit, context)
            else:  # hybrid
                recommendations = self._hybrid_recommendations(user_id, limit, context)
            
            # Enrich recommendations with metadata
            return self._enrich_recommendations(recommendations)
            
        except Exception as e:
            logger.error(f"Error generating recommendations for user {user_id}: {e}")
            # Fall back to popularity-based recommendations
            try:
                recommendations = self._popularity_based(limit, context)
                return self._enrich_recommendations(recommendations)
            except Exception as e2:
                logger.error(f"Error generating fallback recommendations: {e2}")
                return []
    
    def _collaborative_filtering(self, user_id: str, limit: int) -> List[Dict[str, Any]]:
        """
        Generate recommendations using collaborative filtering
        
        Args:
            user_id: User identifier
            limit: Maximum number of recommendations
            
        Returns:
            List of recommended items with scores
        """
        if self.user_factors is None or self.item_factors is None:
            raise ValueError("Matrix factorization model not loaded")
        
        # Get user index
        user_idx = self._get_user_index(user_id)
        
        if user_idx is None:
            # Cold start: fall back to popularity-based
            return self._popularity_based(limit)
        
        # Get user factors
        user_vec = self.user_factors[user_idx]
        
        # Calculate scores for all items
        scores = np.dot(user_vec, self.item_factors.T)
        
        # Get already interacted items to exclude
        interacted_items = self._get_user_interactions(user_id)
        
        # Sort and filter recommendations
        item_indices = np.argsort(-scores)
        
        # Filter out already interacted items
        item_indices = [idx for idx in item_indices if idx not in interacted_items][:limit]
        
        # Create recommendation list
        recommendations = [
            {
                "item_id": self._get_item_id(idx),
                "score": float(scores[idx]),
                "algorithm": "collaborative_filtering"
            }
            for idx in item_indices
        ]
        
        return recommendations
    
    def _content_based(self, user_id: str, limit: int) -> List[Dict[str, Any]]:
        """
        Generate recommendations using content-based filtering
        
        Args:
            user_id: User identifier
            limit: Maximum number of recommendations
            
        Returns:
            List of recommended items with scores
        """
        if self.item_features is None:
            raise ValueError("Item features not loaded")
        
        # Get user's past interactions
        interacted_items = self._get_user_interactions(user_id)
        
        if not interacted_items:
            # Cold start: fall back to popularity-based
            return self._popularity_based(limit)
        
        # Calculate user profile based on interacted items
        user_profile = np.zeros(self.item_features.shape[1])
        for item_idx in interacted_items:
            user_profile += self.item_features[item_idx]
        
        if len(interacted_items) > 0:
            user_profile /= len(interacted_items)
        
        # Calculate similarity scores
        scores = cosine_similarity([user_profile], self.item_features)[0]
        
        # Sort and filter recommendations
        item_indices = np.argsort(-scores)
        
        # Filter out already interacted items
        item_indices = [idx for idx in item_indices if idx not in interacted_items][:limit]
        
        # Create recommendation list
        recommendations = [
            {
                "item_id": self._get_item_id(idx),
                "score": float(scores[idx]),
                "algorithm": "content_based"
            }
            for idx in item_indices
        ]
        
        return recommendations
    
    def _popularity_based(self, limit: int, context: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Generate recommendations based on overall popularity
        
        Args:
            limit: Maximum number of recommendations
            context: Optional context information
            
        Returns:
            List of recommended items with scores
        """
        # Get popular items from feature store
        popular_items = self.feature_store.get_popular_items(limit=limit*2)
        
        # Apply contextual filtering if context is provided
        if context:
            popular_items = self._apply_context_filters(popular_items, context)
        
        # Limit to requested number
        popular_items = popular_items[:limit]
        
        # Create recommendation list
        recommendations = [
            {
                "item_id": item["item_id"],
                "score": float(item["popularity_score"]),
                "algorithm": "popularity_based"
            }
            for item in popular_items
        ]
        
        return recommendations
    
    def _neural_recommendations(
        self, 
        user_id: str, 
        limit: int, 
        context: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Generate recommendations using neural network model
        
        Args:
            user_id: User identifier
            limit: Maximum number of recommendations
            context: Contextual information
            
        Returns:
            List of recommended items with scores
        """
        if "neural" not in self.models:
            raise ValueError("Neural recommendation model not loaded")
        
        # Get user features
        user_features = self.feature_store.get_user_features(user_id)
        
        if not user_features:
            # Cold start: fall back to popularity-based
            return self._popularity_based(limit, context)
        
        # Get all candidate items
        candidate_items = self.feature_store.get_candidate_items()
        
        # Prepare input for the model
        inputs = []
        for item in candidate_items:
            # Combine user features, item features, and context
            input_vector = np.concatenate([
                user_features,
                item["features"],
                self._encode_context(context) if context else np.zeros(10)
            ])
            inputs.append(input_vector)
        
        # Get predictions from the model
        inputs = np.array(inputs)
        scores = self.models["neural"].predict(inputs).flatten()
        
        # Get already interacted items to exclude
        interacted_items = self._get_user_item_ids(user_id)
        
        # Sort items by score
        item_scores = list(zip(candidate_items, scores))
        item_scores.sort(key=lambda x: x[1], reverse=True)
        
        # Filter out already interacted items
        filtered_items = [
            (item, score) for item, score in item_scores
            if item["item_id"] not in interacted_items
        ][:limit]
        
        # Create recommendation list
        recommendations = [
            {
                "item_id": item["item_id"],
                "score": float(score),
                "algorithm": "neural_network"
            }
            for item, score in filtered_items
        ]
        
        return recommendations
    
    def _hybrid_recommendations(
        self, 
        user_id: str, 
        limit: int, 
        context: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Generate recommendations using a hybrid approach
        
        Args:
            user_id: User identifier
            limit: Maximum number of recommendations
            context: Contextual information
            
        Returns:
            List of recommended items with scores
        """
        # Get recommendations from different algorithms
        try:
            collab_recs = self._collaborative_filtering(user_id, limit)
        except Exception:
            collab_recs = []
        
        try:
            content_recs = self._content_based(user_id, limit)
        except Exception:
            content_recs = []
        
        try:
            popularity_recs = self._popularity_based(limit, context)
        except Exception:
            popularity_recs = []
        
        try:
            neural_recs = self._neural_recommendations(user_id, limit, context)
        except Exception:
            neural_recs = []
        
        # Combine all recommendations
        all_recs = {}
        
        # Helper function to add recommendations with weights
        def add_weighted_recs(recs, weight):
            for rec in recs:
                item_id = rec["item_id"]
                if item_id in all_recs:
                    all_recs[item_id]["score"] += rec["score"] * weight
                    all_recs[item_id]["algorithms"].append(rec["algorithm"])
                else:
                    all_recs[item_id] = {
                        "item_id": item_id,
                        "score": rec["score"] * weight,
                        "algorithms": [rec["algorithm"]]
                    }
        
        # Add recommendations with different weights
        add_weighted_recs(collab_recs, 0.4)
        add_weighted_recs(content_recs, 0.3)
        add_weighted_recs(neural_recs, 0.2)
        add_weighted_recs(popularity_recs, 0.1)
        
        # Sort by score and limit
        sorted_recs = sorted(all_recs.values(), key=lambda x: x["score"], reverse=True)[:limit]
        
        # Format the final recommendations
        recommendations = [
            {
                "item_id": rec["item_id"],
                "score": float(rec["score"]),
                "algorithm": "hybrid"
            }
            for rec in sorted_recs
        ]
        
        return recommendations
    
    def _enrich_recommendations(self, recommendations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Enrich recommendations with item metadata
        
        Args:
            recommendations: List of recommendation dictionaries
            
        Returns:
            Enriched recommendations with metadata
        """
        item_ids = [rec["item_id"] for rec in recommendations]
        items_metadata = self.feature_store.get_items_metadata(item_ids)
        
        # Create a lookup dictionary
        metadata_lookup = {item["item_id"]: item for item in items_metadata}
        
        # Enrich recommendations
        enriched = []
        for rec in recommendations:
            item_id = rec["item_id"]
            if item_id in metadata_lookup:
                # Combine recommendation with metadata
                enriched_rec = {**rec, **metadata_lookup[item_id]}
                enriched.append(enriched_rec)
            else:
                # Keep original if metadata not found
                enriched.append(rec)
        
        return enriched
    
    def _get_user_index(self, user_id: str) -> Optional[int]:
        """Get the matrix index for a user ID"""
        # In a real implementation, this would look up the index in a mapping
        # For this example, we'll just return a dummy index
        return 0
    
    def _get_item_id(self, item_index: int) -> str:
        """Get the item ID for a matrix index"""
        # In a real implementation, this would look up the ID in a mapping
        return f"item_{item_index}"
    
    def _get_user_interactions(self, user_id: str) -> List[int]:
        """Get indices of items the user has interacted with"""
        # In a real implementation, this would query the user-item matrix
        return []
    
    def _get_user_item_ids(self, user_id: str) -> List[str]:
        """Get IDs of items the user has interacted with"""
        # In a real implementation, this would query the database
        return []
    
    def _apply_context_filters(
        self, 
        items: List[Dict[str, Any]], 
        context: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Apply contextual filters to items"""
        filtered_items = items.copy()
        
        # Apply filters based on context
        if "category" in context:
            filtered_items = [
                item for item in filtered_items
                if item.get("category") == context["category"]
            ]
        
        if "price_range" in context:
            min_price, max_price = context["price_range"]
            filtered_items = [
                item for item in filtered_items
                if min_price <= item.get("price", 0) <= max_price
            ]
        
        # If too few items remain after filtering, add back some popular items
        if len(filtered_items) < len(items) // 2:
            remaining_count = len(items) // 2 - len(filtered_items)
            excluded_ids = {item["item_id"] for item in filtered_items}
            additional_items = [
                item for item in items
                if item["item_id"] not in excluded_ids
            ][:remaining_count]
            filtered_items.extend(additional_items)
        
        return filtered_items
    
    def _encode_context(self, context: Dict[str, Any]) -> np.ndarray:
        """Encode context information as a vector"""
        # In a real implementation, this would properly encode all context fields
        # For this example, we'll just return a dummy vector
        return np.zeros(10)
    
    def train(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Train recommendation models
        
        Args:
            data: Training data including user-item interactions
            
        Returns:
            Training metrics
        """
        # In a real implementation, this would train the models
        # For this example, we'll just return dummy metrics
        return {
            "collaborative_filtering": {
                "rmse": 0.92,
                "precision@10": 0.31,
                "recall@10": 0.15,
                "training_time": 120
            },
            "neural_network": {
                "rmse": 0.89,
                "precision@10": 0.33,
                "recall@10": 0.17,
                "training_time": 450
            }
        }
    
    def evaluate(self, test_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate recommendation models
        
        Args:
            test_data: Test data for evaluation
            
        Returns:
            Evaluation metrics
        """
        # In a real implementation, this would evaluate the models
        # For this example, we'll just return dummy metrics
        return {
            "collaborative_filtering": {
                "rmse": 0.95,
                "precision@10": 0.29,
                "recall@10": 0.14,
                "ndcg@10": 0.27
            },
            "content_based": {
                "precision@10": 0.25,
                "recall@10": 0.12,
                "ndcg@10": 0.23
            },
            "neural_network": {
                "rmse": 0.91,
                "precision@10": 0.32,
                "recall@10": 0.16,
                "ndcg@10": 0.30
            },
            "hybrid": {
                "precision@10": 0.34,
                "recall@10": 0.18,
                "ndcg@10": 0.32
            }
        }
