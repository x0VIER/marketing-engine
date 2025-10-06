"""
Configuration settings for the Nexus AI Marketing Engine
"""

import os
import yaml
import json
from typing import Dict, Any, List, Optional
from pydantic import BaseSettings, Field, validator

class Settings(BaseSettings):
    """Application settings loaded from environment variables with defaults"""
    
    # Application settings
    APP_NAME: str = "Nexus AI Marketing Engine"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    ENVIRONMENT: str = "development"
    LOG_LEVEL: str = "INFO"
    
    # Server settings
    SERVER_HOST: str = "0.0.0.0"
    SERVER_PORT: int = 8000
    API_PREFIX: str = "/api/v1"
    CORS_ORIGINS: List[str] = ["*"]
    
    # Authentication
    SECRET_KEY: str = "supersecretkey"  # Change in production
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24  # 24 hours
    ALGORITHM: str = "HS256"
    
    # Database settings
    DATABASE_URL: str = "postgresql://postgres:postgres@localhost:5432/nexus_ai"
    DATABASE_POOL_SIZE: int = 5
    DATABASE_MAX_OVERFLOW: int = 10
    
    # Redis settings
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0
    REDIS_PASSWORD: Optional[str] = None
    
    # Kafka settings
    KAFKA_BOOTSTRAP_SERVERS: List[str] = ["localhost:9092"]
    KAFKA_CONSUMER_GROUP: str = "nexus-ai"
    
    # Spark settings
    SPARK_MASTER: str = "local[*]"
    SPARK_APP_NAME: str = "NexusAI"
    SPARK_EXECUTOR_MEMORY: str = "2g"
    SPARK_DRIVER_MEMORY: str = "2g"
    
    # Storage settings
    DATA_DIR: str = "./data"
    MODEL_DIR: str = "./models"
    TEMP_DIR: str = "./tmp"
    
    # Worker settings
    WORKER_CONCURRENCY: int = 4
    CELERY_BROKER_URL: str = "redis://localhost:6379/1"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/1"
    
    # Feature store settings
    FEAST_REPO_PATH: str = "./feature_store"
    FEAST_REGISTRY_PATH: str = "./feature_store/registry.db"
    
    # Model registry settings
    MLFLOW_TRACKING_URI: str = "http://localhost:5000"
    MLFLOW_EXPERIMENT_NAME: str = "nexus-ai"
    
    # Recommendation engine settings
    RECOMMENDER_DEFAULT_MODEL: str = "hybrid"
    RECOMMENDER_NUM_RECOMMENDATIONS: int = 10
    RECOMMENDER_CACHE_TTL: int = 3600  # 1 hour
    
    # Segmentation settings
    SEGMENTATION_DEFAULT_MODEL: str = "kmeans"
    SEGMENTATION_NUM_CLUSTERS: int = 8
    SEGMENTATION_FEATURES: List[str] = [
        "recency", "frequency", "monetary", "engagement", "product_diversity"
    ]
    
    # A/B testing settings
    AB_TEST_MIN_SAMPLE_SIZE: int = 1000
    AB_TEST_SIGNIFICANCE_LEVEL: float = 0.05
    AB_TEST_POWER: float = 0.8
    
    # Monitoring settings
    ENABLE_METRICS: bool = True
    METRICS_PORT: int = 9090
    SENTRY_DSN: Optional[str] = None
    
    # Email settings
    SMTP_HOST: str = "smtp.gmail.com"
    SMTP_PORT: int = 587
    SMTP_USER: str = ""
    SMTP_PASSWORD: str = ""
    EMAIL_FROM: str = "nexus-ai@example.com"
    
    # Integration settings
    GOOGLE_ANALYTICS_KEY: Optional[str] = None
    FACEBOOK_API_KEY: Optional[str] = None
    SHOPIFY_API_KEY: Optional[str] = None
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True
    
    def load_from_file(self, file_path: str) -> None:
        """Load settings from a YAML or JSON file"""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Config file not found: {file_path}")
        
        _, ext = os.path.splitext(file_path)
        
        if ext.lower() in ('.yaml', '.yml'):
            with open(file_path, 'r') as f:
                config_data = yaml.safe_load(f)
        elif ext.lower() == '.json':
            with open(file_path, 'r') as f:
                config_data = json.load(f)
        else:
            raise ValueError(f"Unsupported config file format: {ext}")
        
        # Update settings
        for key, value in config_data.items():
            if hasattr(self, key):
                setattr(self, key, value)
    
    @validator('ENVIRONMENT')
    def validate_environment(cls, v):
        """Validate environment setting"""
        allowed = ['development', 'staging', 'production', 'testing']
        if v not in allowed:
            raise ValueError(f"Environment must be one of {allowed}")
        return v
    
    def get_database_connection_args(self) -> Dict[str, Any]:
        """Get SQLAlchemy database connection arguments"""
        return {
            "pool_size": self.DATABASE_POOL_SIZE,
            "max_overflow": self.DATABASE_MAX_OVERFLOW,
            "pool_pre_ping": True,
        }
    
    def get_spark_conf(self) -> Dict[str, str]:
        """Get Spark configuration"""
        return {
            "spark.app.name": self.SPARK_APP_NAME,
            "spark.executor.memory": self.SPARK_EXECUTOR_MEMORY,
            "spark.driver.memory": self.SPARK_DRIVER_MEMORY,
            "spark.sql.session.timeZone": "UTC",
        }
    
    def get_kafka_consumer_config(self) -> Dict[str, Any]:
        """Get Kafka consumer configuration"""
        return {
            "bootstrap.servers": ",".join(self.KAFKA_BOOTSTRAP_SERVERS),
            "group.id": self.KAFKA_CONSUMER_GROUP,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,
        }
    
    def get_kafka_producer_config(self) -> Dict[str, Any]:
        """Get Kafka producer configuration"""
        return {
            "bootstrap.servers": ",".join(self.KAFKA_BOOTSTRAP_SERVERS),
            "acks": "all",
        }

# Create settings instance
settings = Settings()

# Environment-specific configurations
if settings.ENVIRONMENT == "production":
    settings.DEBUG = False
    settings.CORS_ORIGINS = [
        "https://app.nexusai.com",
        "https://api.nexusai.com"
    ]
elif settings.ENVIRONMENT == "staging":
    settings.DEBUG = True
    settings.CORS_ORIGINS = [
        "https://staging.nexusai.com",
        "http://localhost:3000"
    ]
elif settings.ENVIRONMENT == "development":
    settings.DEBUG = True
    # Default development settings are fine
elif settings.ENVIRONMENT == "testing":
    settings.DEBUG = True
    settings.DATABASE_URL = "sqlite:///./test.db"
    settings.REDIS_DB = 9  # Use a separate Redis DB for testing
