"""
Customer Segmentation Module for the Nexus AI Marketing Platform
Implements various clustering and segmentation algorithms
"""

import os
import pickle
import logging
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional, Tuple, Union
from datetime import datetime
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers

from src.config import settings
from src.data.feature_store import FeatureStore
from src.utils.cache import cache_result

logger = logging.getLogger(__name__)

class CustomerSegmentation:
    """
    Customer segmentation engine that groups customers based on behavior,
    demographics, and purchasing patterns using various clustering algorithms.
    """
    
    def __init__(self):
        """Initialize the segmentation engine"""
        self.feature_store = FeatureStore()
        self.model_dir = os.path.join(settings.MODEL_DIR, "segmentation")
        os.makedirs(self.model_dir, exist_ok=True)
        
        # Default segmentation parameters
        self.default_features = settings.SEGMENTATION_FEATURES
        self.default_num_clusters = settings.SEGMENTATION_NUM_CLUSTERS
        
        # Load or initialize models
        self.models = {}
        self.scalers = {}
        self.pca_models = {}
        self.feature_importance = {}
        
        # Load models if they exist
        self._load_models()
    
    def _load_models(self):
        """Load pre-trained segmentation models"""
        try:
            # Load KMeans model
            kmeans_path = os.path.join(self.model_dir, "kmeans.pkl")
            if os.path.exists(kmeans_path):
                with open(kmeans_path, "rb") as f:
                    self.models["kmeans"] = pickle.load(f)
                logger.info("Loaded KMeans model")
            
            # Load DBSCAN model
            dbscan_path = os.path.join(self.model_dir, "dbscan.pkl")
            if os.path.exists(dbscan_path):
                with open(dbscan_path, "rb") as f:
                    self.models["dbscan"] = pickle.load(f)
                logger.info("Loaded DBSCAN model")
            
            # Load GMM model
            gmm_path = os.path.join(self.model_dir, "gmm.pkl")
            if os.path.exists(gmm_path):
                with open(gmm_path, "rb") as f:
                    self.models["gmm"] = pickle.load(f)
                logger.info("Loaded GMM model")
            
            # Load hierarchical clustering model
            hierarchical_path = os.path.join(self.model_dir, "hierarchical.pkl")
            if os.path.exists(hierarchical_path):
                with open(hierarchical_path, "rb") as f:
                    self.models["hierarchical"] = pickle.load(f)
                logger.info("Loaded hierarchical clustering model")
            
            # Load autoencoder model
            autoencoder_path = os.path.join(self.model_dir, "autoencoder")
            if os.path.exists(autoencoder_path):
                self.models["autoencoder"] = tf.keras.models.load_model(autoencoder_path)
                logger.info("Loaded autoencoder model")
            
            # Load scalers
            scaler_path = os.path.join(self.model_dir, "scalers.pkl")
            if os.path.exists(scaler_path):
                with open(scaler_path, "rb") as f:
                    self.scalers = pickle.load(f)
                logger.info("Loaded feature scalers")
            
            # Load PCA models
            pca_path = os.path.join(self.model_dir, "pca_models.pkl")
            if os.path.exists(pca_path):
                with open(pca_path, "rb") as f:
                    self.pca_models = pickle.load(f)
                logger.info("Loaded PCA models")
            
            # Load feature importance
            importance_path = os.path.join(self.model_dir, "feature_importance.pkl")
            if os.path.exists(importance_path):
                with open(importance_path, "rb") as f:
                    self.feature_importance = pickle.load(f)
                logger.info("Loaded feature importance")
            
        except Exception as e:
            logger.error(f"Error loading segmentation models: {e}")
            # Continue with initialization even if loading fails
    
    @cache_result(ttl=3600)  # Cache for 1 hour
    def get_segments(
        self, 
        criteria: Optional[Dict[str, Any]] = None,
        algorithm: str = "kmeans",
        include_customers: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Get customer segments based on specified criteria
        
        Args:
            criteria: Filtering criteria for segmentation
            algorithm: Segmentation algorithm to use
            include_customers: Whether to include customer IDs in each segment
            
        Returns:
            List of segments with their characteristics
        """
        if algorithm not in self.models and algorithm != "rfm":
            algorithm = "kmeans"  # Default to kmeans if invalid algorithm specified
        
        try:
            if algorithm == "rfm":
                segments = self._rfm_segmentation(criteria)
            else:
                segments = self._model_based_segmentation(algorithm, criteria)
            
            # Enrich segments with additional metadata
            return self._enrich_segments(segments, include_customers)
            
        except Exception as e:
            logger.error(f"Error generating segments: {e}")
            # Fall back to basic RFM segmentation
            try:
                segments = self._rfm_segmentation(criteria)
                return self._enrich_segments(segments, include_customers)
            except Exception as e2:
                logger.error(f"Error generating fallback segments: {e2}")
                return []
    
    def _rfm_segmentation(self, criteria: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Perform RFM (Recency, Frequency, Monetary) segmentation
        
        Args:
            criteria: Filtering criteria
            
        Returns:
            List of RFM segments
        """
        # Get RFM data from feature store
        rfm_data = self.feature_store.get_rfm_data(criteria)
        
        # Define RFM score ranges
        recency_bins = [0, 7, 30, 90, 180, float('inf')]
        frequency_bins = [0, 1, 2, 5, 10, float('inf')]
        monetary_bins = [0, 50, 100, 250, 500, float('inf')]
        
        recency_labels = [5, 4, 3, 2, 1]  # Smaller is better for recency
        frequency_labels = [1, 2, 3, 4, 5]  # Larger is better for frequency
        monetary_labels = [1, 2, 3, 4, 5]  # Larger is better for monetary
        
        # Calculate RFM scores
        rfm_segments = []
        
        # Group customers by RFM scores
        for r_score in range(1, 6):
            for f_score in range(1, 6):
                for m_score in range(1, 6):
                    # Filter customers with these scores
                    segment_customers = [
                        c for c in rfm_data
                        if (
                            self._get_bin_label(c["recency_days"], recency_bins, recency_labels) == r_score and
                            self._get_bin_label(c["frequency"], frequency_bins, frequency_labels) == f_score and
                            self._get_bin_label(c["monetary"], monetary_bins, monetary_labels) == m_score
                        )
                    ]
                    
                    if segment_customers:
                        # Calculate segment metrics
                        avg_recency = sum(c["recency_days"] for c in segment_customers) / len(segment_customers)
                        avg_frequency = sum(c["frequency"] for c in segment_customers) / len(segment_customers)
                        avg_monetary = sum(c["monetary"] for c in segment_customers) / len(segment_customers)
                        
                        # Assign segment name based on RFM score
                        segment_name = self._get_rfm_segment_name(r_score, f_score, m_score)
                        
                        segment = {
                            "segment_id": f"rfm_{r_score}{f_score}{m_score}",
                            "name": segment_name,
                            "size": len(segment_customers),
                            "algorithm": "rfm",
                            "characteristics": {
                                "avg_recency_days": avg_recency,
                                "avg_frequency": avg_frequency,
                                "avg_monetary": avg_monetary,
                                "recency_score": r_score,
                                "frequency_score": f_score,
                                "monetary_score": m_score,
                                "rfm_score": r_score + f_score + m_score
                            },
                            "customer_ids": [c["customer_id"] for c in segment_customers] if len(segment_customers) <= 1000 else []
                        }
                        
                        rfm_segments.append(segment)
        
        # Sort segments by size
        rfm_segments.sort(key=lambda x: x["size"], reverse=True)
        
        return rfm_segments
    
    def _model_based_segmentation(
        self, 
        algorithm: str, 
        criteria: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Perform model-based segmentation using pre-trained clustering models
        
        Args:
            algorithm: Clustering algorithm to use
            criteria: Filtering criteria
            
        Returns:
            List of segments
        """
        if algorithm not in self.models:
            raise ValueError(f"Model for algorithm '{algorithm}' not found")
        
        # Get customer features from feature store
        customer_features = self.feature_store.get_customer_features(criteria)
        
        if not customer_features:
            return []
        
        # Extract feature matrix and customer IDs
        customer_ids = [c["customer_id"] for c in customer_features]
        feature_matrix = np.array([c["features"] for c in customer_features])
        
        # Scale features
        if algorithm in self.scalers:
            feature_matrix = self.scalers[algorithm].transform(feature_matrix)
        
        # Apply dimensionality reduction for visualization if PCA model exists
        pca_coords = None
        if algorithm in self.pca_models:
            pca_coords = self.pca_models[algorithm].transform(feature_matrix)
        
        # Get cluster assignments
        model = self.models[algorithm]
        
        if algorithm == "autoencoder":
            # For autoencoder, use the encoded representation for clustering
            encoded_features = model.encoder(feature_matrix).numpy()
            # Use KMeans on the encoded features
            kmeans = KMeans(n_clusters=self.default_num_clusters)
            cluster_labels = kmeans.fit_predict(encoded_features)
        else:
            # For other algorithms, use the model directly
            cluster_labels = model.predict(feature_matrix)
        
        # Group customers by cluster
        clusters = {}
        for i, cluster_id in enumerate(cluster_labels):
            cluster_id = int(cluster_id)  # Convert to int for consistency
            if cluster_id not in clusters:
                clusters[cluster_id] = []
            
            customer_data = {
                "customer_id": customer_ids[i],
                "features": feature_matrix[i].tolist(),
                "pca_coords": pca_coords[i].tolist() if pca_coords is not None else None
            }
            clusters[cluster_id].append(customer_data)
        
        # Create segment objects
        segments = []
        for cluster_id, customers in clusters.items():
            # Skip noise cluster in DBSCAN (-1)
            if algorithm == "dbscan" and cluster_id == -1:
                continue
            
            # Calculate cluster centroid
            centroid = np.mean([c["features"] for c in customers], axis=0)
            
            # Get feature names
            feature_names = self.default_features
            
            # Calculate top distinguishing features
            if algorithm in self.feature_importance and feature_names:
                top_features = self._get_top_features(
                    centroid, 
                    feature_names, 
                    self.feature_importance[algorithm]
                )
            else:
                top_features = []
            
            # Create segment object
            segment = {
                "segment_id": f"{algorithm}_{cluster_id}",
                "name": self._generate_segment_name(algorithm, cluster_id, top_features),
                "size": len(customers),
                "algorithm": algorithm,
                "characteristics": {
                    "centroid": centroid.tolist(),
                    "top_features": top_features,
                    "cohesion": self._calculate_cohesion(customers, centroid),
                    "avg_customer_value": self._calculate_avg_value(customers)
                },
                "customer_ids": [c["customer_id"] for c in customers] if len(customers) <= 1000 else []
            }
            
            segments.append(segment)
        
        # Sort segments by size
        segments.sort(key=lambda x: x["size"], reverse=True)
        
        return segments
    
    def _enrich_segments(
        self, 
        segments: List[Dict[str, Any]], 
        include_customers: bool
    ) -> List[Dict[str, Any]]:
        """
        Enrich segments with additional metadata and metrics
        
        Args:
            segments: List of segment dictionaries
            include_customers: Whether to include customer IDs
            
        Returns:
            Enriched segments with additional metadata
        """
        enriched_segments = []
        
        for segment in segments:
            # Get customer IDs for this segment
            customer_ids = segment.get("customer_ids", [])
            
            # If we have customer IDs, get additional metrics
            if customer_ids:
                # Get aggregate metrics for these customers
                metrics = self.feature_store.get_customer_metrics(customer_ids)
                
                # Add metrics to segment characteristics
                if metrics:
                    segment["characteristics"].update(metrics)
            
            # Remove customer IDs if not requested
            if not include_customers and "customer_ids" in segment:
                del segment["customer_ids"]
            
            enriched_segments.append(segment)
        
        return enriched_segments
    
    def _get_bin_label(self, value: float, bins: List[float], labels: List[int]) -> int:
        """Assign a bin label based on value ranges"""
        for i in range(len(bins) - 1):
            if bins[i] <= value < bins[i + 1]:
                return labels[i]
        return labels[-1]
    
    def _get_rfm_segment_name(self, r: int, f: int, m: int) -> str:
        """Generate a descriptive name for an RFM segment"""
        rfm_score = r + f + m
        
        if r >= 4 and f >= 4 and m >= 4:
            return "Champions"
        elif r >= 3 and f >= 3 and m >= 3:
            return "Loyal Customers"
        elif r >= 4 and f >= 1 and m >= 4:
            return "Recent Big Spenders"
        elif r >= 4 and f <= 2 and m <= 2:
            return "New Customers"
        elif r <= 2 and f >= 4 and m >= 4:
            return "At Risk High Value"
        elif r <= 2 and f >= 3 and m <= 3:
            return "At Risk Regular"
        elif r <= 2 and f <= 2 and m >= 3:
            return "Lost Big Spenders"
        elif r <= 2 and f <= 2 and m <= 2:
            return "Lost Low Value"
        else:
            return f"Segment RFM-{r}{f}{m}"
    
    def _generate_segment_name(
        self, 
        algorithm: str, 
        cluster_id: int, 
        top_features: List[Dict[str, Any]]
    ) -> str:
        """Generate a descriptive name for a segment based on its characteristics"""
        if not top_features:
            return f"Segment {cluster_id}"
        
        # Get the top 2 distinguishing features
        features = top_features[:2]
        
        # Create a name based on feature values
        name_parts = []
        for feature in features:
            if feature["direction"] == "high":
                name_parts.append(f"High {feature['name']}")
            else:
                name_parts.append(f"Low {feature['name']}")
        
        return " & ".join(name_parts)
    
    def _get_top_features(
        self, 
        centroid: np.ndarray, 
        feature_names: List[str], 
        feature_importance: Dict[str, float]
    ) -> List[Dict[str, Any]]:
        """
        Identify top distinguishing features for a segment
        
        Args:
            centroid: Cluster centroid
            feature_names: Names of features
            feature_importance: Feature importance scores
            
        Returns:
            List of top distinguishing features with their direction and importance
        """
        # Calculate how far each feature is from the global mean (0 after scaling)
        feature_deviations = np.abs(centroid)
        
        # Combine with feature importance
        feature_scores = []
        for i, name in enumerate(feature_names):
            if i < len(centroid):
                score = feature_deviations[i] * feature_importance.get(name, 1.0)
                direction = "high" if centroid[i] > 0 else "low"
                feature_scores.append({
                    "name": name,
                    "score": score,
                    "value": centroid[i],
                    "direction": direction,
                    "importance": feature_importance.get(name, 1.0)
                })
        
        # Sort by score
        feature_scores.sort(key=lambda x: x["score"], reverse=True)
        
        return feature_scores
    
    def _calculate_cohesion(self, customers: List[Dict[str, Any]], centroid: np.ndarray) -> float:
        """Calculate cluster cohesion (average distance to centroid)"""
        if not customers:
            return 0.0
        
        distances = []
        for customer in customers:
            features = np.array(customer["features"])
            distance = np.linalg.norm(features - centroid)
            distances.append(distance)
        
        return float(np.mean(distances))
    
    def _calculate_avg_value(self, customers: List[Dict[str, Any]]) -> float:
        """Calculate average customer value (placeholder)"""
        # In a real implementation, this would calculate LTV or other value metrics
        return 100.0
    
    def train(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Train segmentation models
        
        Args:
            data: Training data including customer features
            
        Returns:
            Training metrics
        """
        # In a real implementation, this would train the models
        # For this example, we'll just return dummy metrics
        return {
            "kmeans": {
                "silhouette_score": 0.68,
                "calinski_harabasz_score": 124.5,
                "davies_bouldin_score": 0.62,
                "training_time": 45
            },
            "dbscan": {
                "silhouette_score": 0.72,
                "noise_ratio": 0.05,
                "training_time": 120
            },
            "gmm": {
                "bic": 12450.3,
                "aic": 12100.8,
                "training_time": 75
            }
        }
    
    def evaluate(self, test_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate segmentation models
        
        Args:
            test_data: Test data for evaluation
            
        Returns:
            Evaluation metrics
        """
        # In a real implementation, this would evaluate the models
        # For this example, we'll just return dummy metrics
        return {
            "kmeans": {
                "silhouette_score": 0.65,
                "calinski_harabasz_score": 118.2,
                "davies_bouldin_score": 0.68
            },
            "dbscan": {
                "silhouette_score": 0.70,
                "noise_ratio": 0.06
            },
            "gmm": {
                "bic": 12500.5,
                "aic": 12150.2
            },
            "hierarchical": {
                "silhouette_score": 0.63,
                "calinski_harabasz_score": 105.8
            },
            "autoencoder": {
                "reconstruction_error": 0.15,
                "silhouette_score": 0.67
            }
        }
