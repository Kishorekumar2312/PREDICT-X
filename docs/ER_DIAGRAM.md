# PredictX – Entity-Relationship (ER) Diagram

PredictX uses SQLAlchemy ORM (`backend/database.py`), supporting SQLite for local development and PostgreSQL for production deployments.

```mermaid
erDiagram
    MACHINES ||--o{ SENSOR_READINGS : "records"
    MACHINES ||--o{ PREDICTION_RECORDS : "generates"
    MACHINES ||--o{ MAINTENANCE_TASKS : "schedules"

    MACHINES {
        int id PK
        string machine_id UK
        string name
        string machine_type
        string location
        string status
        float health_score
        float failure_probability
        float rul_days
        datetime last_updated
    }

    SENSOR_READINGS {
        int id PK
        string machine_id FK
        datetime timestamp
        float air_temperature
        float process_temperature
        float rotational_speed
        float torque
        float tool_wear
        float vibration
        float pressure
        boolean machine_failure
    }

    PREDICTION_RECORDS {
        int id PK
        string machine_id FK
        datetime created_at
        boolean predicted_failure
        float failure_probability
        float rul_days
        float health_score
        string health_status
        string model_used
    }

    MAINTENANCE_TASKS {
        int id PK
        string machine_id FK
        string priority
        string issue
        text recommendation
        string scheduled_date
        float estimated_downtime_hours
        string status
        datetime created_at
    }

    UPLOADED_MANUALS {
        int id PK
        string filename UK
        string file_type
        int chunk_count
        datetime uploaded_at
    }

    MODEL_RUNS {
        int id PK
        datetime run_at
        string best_classifier
        float accuracy
        float precision
        float recall
        float f1_score
        float roc_auc
        float lstm_rmse
        float lstm_mae
        float lstm_r2
    }
```
