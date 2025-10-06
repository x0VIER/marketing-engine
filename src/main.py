#!/usr/bin/env python3
"""
Nexus AI: Hyper-Personalized Marketing Engine
Main application entry point
"""

import os
import sys
import logging
import argparse
from datetime import datetime
from typing import Dict, Any

# Add src directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.api.server import create_app
from src.config import settings
from src.core.logging import setup_logging
from src.data.pipeline import DataPipeline
from src.models.manager import ModelManager
from src.services.scheduler import TaskScheduler

# Setup logging
logger = setup_logging()

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Nexus AI Marketing Engine")
    parser.add_argument(
        "--mode", 
        type=str, 
        default="server", 
        choices=["server", "worker", "pipeline", "train", "evaluate"],
        help="Application mode"
    )
    parser.add_argument(
        "--config", 
        type=str, 
        default=None,
        help="Path to configuration file"
    )
    parser.add_argument(
        "--log-level", 
        type=str, 
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level"
    )
    return parser.parse_args()

def run_server():
    """Run the API server"""
    logger.info("Starting Nexus AI API server")
    app = create_app()
    import uvicorn
    uvicorn.run(
        app,
        host=settings.SERVER_HOST,
        port=settings.SERVER_PORT,
        log_level=settings.LOG_LEVEL.lower()
    )

def run_worker():
    """Run the background worker for async tasks"""
    logger.info("Starting Nexus AI background worker")
    from src.worker.celery_app import celery_app
    argv = [
        'worker',
        '--loglevel=info',
        f'--concurrency={settings.WORKER_CONCURRENCY}',
        '--without-gossip',
        '--without-mingle',
    ]
    celery_app.worker_main(argv)

def run_pipeline(pipeline_name=None):
    """Run a data pipeline job"""
    logger.info(f"Starting data pipeline: {pipeline_name or 'all'}")
    pipeline = DataPipeline()
    
    if pipeline_name:
        pipeline.run_pipeline(pipeline_name)
    else:
        pipeline.run_all()

def train_models(model_name=None):
    """Train machine learning models"""
    logger.info(f"Training models: {model_name or 'all'}")
    model_manager = ModelManager()
    
    if model_name:
        model_manager.train(model_name)
    else:
        model_manager.train_all()

def evaluate_models(model_name=None):
    """Evaluate machine learning models"""
    logger.info(f"Evaluating models: {model_name or 'all'}")
    model_manager = ModelManager()
    
    if model_name:
        results = model_manager.evaluate(model_name)
    else:
        results = model_manager.evaluate_all()
    
    logger.info(f"Evaluation results: {results}")

def main():
    """Main entry point"""
    args = parse_args()
    
    # Override settings with command line arguments
    if args.config:
        settings.load_from_file(args.config)
    
    if args.log_level:
        settings.LOG_LEVEL = args.log_level
    
    # Run in the specified mode
    if args.mode == "server":
        run_server()
    elif args.mode == "worker":
        run_worker()
    elif args.mode == "pipeline":
        run_pipeline()
    elif args.mode == "train":
        train_models()
    elif args.mode == "evaluate":
        evaluate_models()
    else:
        logger.error(f"Unknown mode: {args.mode}")
        sys.exit(1)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("Shutting down gracefully")
        sys.exit(0)
    except Exception as e:
        logger.critical(f"Unhandled exception: {e}", exc_info=True)
        sys.exit(1)
