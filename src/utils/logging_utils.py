"""
Logging utilities for the project.
"""

import logging
import sys
from pathlib import Path
from typing import Optional
from datetime import datetime


def setup_logging(
    log_file: Optional[str] = None,
    level: str = "INFO",
    log_dir: str = "./logs"
) -> logging.Logger:
    """
    Set up logging configuration for the project.
    
    Args:
        log_file: Log file name (if None, uses timestamp)
        level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_dir: Directory for log files
    
    Returns:
        Configured logger
    """
    # Create logs directory
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    
    # Create log file name if not provided
    if log_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = f"experiment_{timestamp}.log"
    
    log_path = Path(log_dir) / log_file
    
    # Configure logging
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    logger = logging.getLogger("vasopressor_timing")
    logger.info(f"Logging initialized. Log file: {log_path}")
    logger.info(f"Log level: {level}")
    
    return logger


class ExperimentLogger:
    """Logger for tracking experiment progress and metrics."""
    
    def __init__(self, experiment_name: str, log_dir: str = "./logs"):
        """
        Initialize experiment logger.
        
        Args:
            experiment_name: Name of the experiment
            log_dir: Directory for log files
        """
        self.experiment_name = experiment_name
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = self.log_dir / f"{experiment_name}_{timestamp}.log"
        
        self.logger = logging.getLogger(experiment_name)
        
        # Prevent duplicate handlers
        if not self.logger.handlers:
            handler = logging.FileHandler(self.log_file)
            handler.setFormatter(
                logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
            )
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)
    
    def log_config(self, config: dict):
        """Log configuration parameters."""
        self.logger.info("=" * 80)
        self.logger.info(f"Experiment: {self.experiment_name}")
        self.logger.info("=" * 80)
        self.logger.info("Configuration:")
        self._log_dict(config, indent=2)
    
    def log_metrics(self, metrics: dict, epoch: Optional[int] = None, phase: str = ""):
        """
        Log metrics.
        
        Args:
            metrics: Dictionary of metric names and values
            epoch: Epoch number (if applicable)
            phase: Phase name (e.g., 'train', 'val', 'test')
        """
        prefix = ""
        if epoch is not None:
            prefix += f"Epoch {epoch}"
        if phase:
            prefix += f" [{phase}]"
        
        if prefix:
            self.logger.info(f"{prefix}:")
        
        for name, value in metrics.items():
            if isinstance(value, float):
                self.logger.info(f"  {name}: {value:.4f}")
            else:
                self.logger.info(f"  {name}: {value}")
    
    def log_step(self, message: str):
        """Log a major step in the experiment."""
        self.logger.info("")
        self.logger.info("-" * 80)
        self.logger.info(message)
        self.logger.info("-" * 80)
    
    def log_cohort_stats(self, stats: dict):
        """Log cohort statistics."""
        self.log_step("Cohort Statistics")
        self._log_dict(stats, indent=2)
    
    def _log_dict(self, d: dict, indent: int = 0):
        """Recursively log dictionary contents."""
        for key, value in d.items():
            if isinstance(value, dict):
                self.logger.info(" " * indent + f"{key}:")
                self._log_dict(value, indent + 2)
            else:
                self.logger.info(" " * indent + f"{key}: {value}")
    
    def info(self, message: str):
        """Log info message."""
        self.logger.info(message)
    
    def warning(self, message: str):
        """Log warning message."""
        self.logger.warning(message)
    
    def error(self, message: str):
        """Log error message."""
        self.logger.error(message)


if __name__ == "__main__":
    # Test logging
    logger = setup_logging(level="INFO")
    
    logger.info("This is an info message")
    logger.warning("This is a warning message")
    logger.error("This is an error message")
    
    # Test experiment logger
    exp_logger = ExperimentLogger("test_experiment")
    
    exp_logger.log_config({
        'experiment': {
            'random_seed': 42,
            'landmark': 24
        },
        'model': {
            'n_layers': 4,
            'hidden_dim': 256
        }
    })
    
    exp_logger.log_metrics({
        'loss': 0.345,
        'auroc': 0.812,
        'auprc': 0.678
    }, epoch=10, phase='val')
    
    print(f"\nLog file created at: {exp_logger.log_file}")
