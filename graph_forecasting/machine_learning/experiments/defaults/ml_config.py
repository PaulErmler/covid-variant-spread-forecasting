"""
Default machine learning training configurations.

Provides MLConfig dataclass with training hyperparameters.
"""

from dataclasses import dataclass


@dataclass
class MLConfig:
    """
    Configuration for training hyperparameters.
    
    Attributes:
        learning_rate: Learning rate for optimizer
        max_epochs: Maximum number of training epochs
        patience: Early stopping patience (epochs without improvement)
        accumulate_grad_batches: Number of batches to accumulate gradients over
        accelerator: PyTorch Lightning accelerator ('auto', 'cpu', 'gpu')
        devices: Number of devices to use
        log_every_n_steps: How often to log metrics
        scheduler_T_0: Number of epochs until the first restart
        scheduler_T_mult: Factor by which T_i increases after each restart
        scheduler_eta_min: Minimum learning rate
    """
    learning_rate: float = 1e-3
    max_epochs: int = 500
    patience: int = 50
    accumulate_grad_batches: int = 8
    accelerator: str = "auto"
    devices: int = 1
    log_every_n_steps: int = 1
    # CosineAnnealingWarmRestarts scheduler configuration
    use_lr_scheduler: bool = False
    scheduler_T_0: int = 50
    scheduler_T_mult: int = 1
    scheduler_eta_min: float = 1e-5


DEFAULT_ML_CONFIG = MLConfig()

