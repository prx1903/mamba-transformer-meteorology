from dataclasses import dataclass


@dataclass
class SystemConfig:
    # Reproducibility
    seed: int = 42

    # Data dimensions
    num_features: int = 4  # temperature, humidity, wind_speed, pressure
    num_locations: int = 8
    seq_len: int = 48
    num_classes: int = 2

    # Synthetic dataset sizes
    dataset_mode: str = "synthetic"
    regression_target_name: str = ""
    train_samples: int = 2048
    val_samples: int = 512
    calibration_samples: int = 512
    test_samples: int = 512
    extreme_event_probability: float = 0.30

    # Model hyperparameters
    hidden_dim: int = 100
    num_blocks: int = 3
    temporal_kernel_size: int = 5
    mamba_d_state: int = 16
    mamba_d_conv: int = 4
    mamba_expand: int = 1
    transformer_dim_feedforward: int = 200
    benchmark_parameter_tolerance: float = 0.05
    dropout: float = 0.10

    # Training hyperparameters
    batch_size: int = 32
    epochs: int = 50
    learning_rate: float = 2.0e-3
    weight_decay: float = 1.0e-4
    # Default is the baseline; train.py overrides this through LAMBDA_SETTINGS.
    lambda_physics: float = 0.0
    classification_threshold: float = 0.5
    classification_loss_weight: float = 2.0
    use_focal_loss: bool = False
    focal_gamma: float = 2.0
    early_stopping_metric: str = "val_f1_best_threshold"
    use_amp: bool = False
    amp_dtype: str = "float16"
    local_cpu_smoke_mode: bool = False

    # Real meteorological tabular data settings
    real_data_source: str = "open_meteo"
    real_target_type: str = "weather_only"
    real_data_path: str = "data/processed/open_meteo_weather_prepared.csv"
    real_timestamp_column: str = "timestamp"
    real_location_column: str = "location"
    real_temperature_column: str = "temperature"
    real_humidity_column: str = "humidity"
    real_wind_speed_column: str = "wind_speed"
    real_pressure_column: str = "pressure"
    real_precipitation_column: str = "precipitation"
    real_target_column: str = "target_temperature_next"
    real_target_is_voltage: bool = False
    real_seq_len: int = 48
    real_prediction_horizon: int = 1
    real_train_ratio: float = 0.70
    real_calibration_ratio: float = 0.15
    real_test_ratio: float = 0.15
    real_extreme_quantile: float = 0.90
    real_missing_strategy: str = "interpolate"
    normalize_real_features: bool = True

    # Voltage and meteorological constants
    BASE_VOLTAGE: float = 1.00
    VOLTAGE_MIN: float = 0.92
    VOLTAGE_MAX: float = 1.08
    VOLTAGE_HIGH_SAFE_LIMIT: float = 1.04
    VOLTAGE_EXTREME_SAFE_LIMIT: float = 0.99
    VOLTAGE_WEATHER_RISK_LIMIT: float = 1.00
    VOLTAGE_CLASS_RISK_LIMIT: float = 1.01

    TEMP_COMFORT: float = 24.0
    TEMP_HIGH_THRESHOLD: float = 35.0
    WIND_LOW_THRESHOLD: float = 4.0
    WIND_NOMINAL: float = 6.0
    WIND_EXTREME_THRESHOLD: float = 18.0
    PRESSURE_NOMINAL: float = 1013.0
    PRESSURE_LOW_THRESHOLD: float = 995.0

    # Synthetic target coefficients
    alpha_temp: float = 0.0020
    alpha_wind: float = 0.0030
    alpha_pressure: float = 0.0008
    voltage_noise_std: float = 0.006

    # Differentiable physics penalty weights
    voltage_bound_penalty_weight: float = 1.0
    wind_voltage_penalty_weight: float = 1.5
    weather_risk_penalty_weight: float = 1.5
    classification_consistency_penalty_weight: float = 0.75
    CLASSIFICATION_EXTREME_PROB_THRESHOLD: float = 0.65

    # Used only by train.py sanity checks to force a differentiable violation.
    sanity_voltage_offset: float = 0.25


CONFIG = SystemConfig()
