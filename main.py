
#  AI-Driven Electronic Brakeforce Distribution
#  (Simulated ML Model for Intelligent Braking)
#  Created by Saswata Acharya


import numpy as np
import pandas as pd
import random
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt


# This is a rule-based logic (used for synthetic labels)

def simulate_ebd(wheel_speeds, weight_distribution, traction_levels):
    """
    Baseline EBD logic to generate training labels.
    Simulates how an intelligent system might compute brake forces.
    """
    assert len(wheel_speeds) == 4
    assert len(weight_distribution) == 4
    assert len(traction_levels) == 4

    normalized_factors = []
    for i in range(4):
        factor = weight_distribution[i] * traction_levels[i] / max(wheel_speeds[i], 1)
        normalized_factors.append(factor)

    total = sum(normalized_factors)
    if total == 0:
        return [25.0, 25.0, 25.0, 25.0]

    brake_force_distribution = [(f / total) * 100 for f in normalized_factors]
    return brake_force_distribution


# Here we have generated synthetic Dataset.

def generate_synthetic_data(n_samples=10000):
    """
    Generate synthetic EBD data for training.
    """
    data = []
    for _ in range(n_samples):
        # Randomized vehicle and road parameters
        wheel_speeds = [random.uniform(20, 120) for _ in range(4)]
        weight_distribution = [random.uniform(200, 600) for _ in range(4)]
        traction_levels = [random.uniform(0.4, 1.0) for _ in range(4)]

        # Ground truth (from physics-based rule)
        brake_forces = simulate_ebd(wheel_speeds, weight_distribution, traction_levels)

        # Combine all features and labels
        row = wheel_speeds + weight_distribution + traction_levels + brake_forces
        data.append(row)

    columns = [
        "wheel_FL", "wheel_FR", "wheel_RL", "wheel_RR",
        "weight_FL", "weight_FR", "weight_RL", "weight_RR",
        "traction_FL", "traction_FR", "traction_RL", "traction_RR",
        "brake_FL", "brake_FR", "brake_RL", "brake_RR"
    ]
    return pd.DataFrame(data, columns=columns)


# Training of the ML model

def train_ebd_model(data):
    """
    Train RandomForest models to predict brake force for each wheel.
    """
    X = data.iloc[:, :12]   # 12 input features
    y = data.iloc[:, 12:]   # 4 target outputs (brake distribution)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=120, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    score = r2_score(y_test, y_pred)
    print(f"✅ Model R² Score: {score:.3f}")
    return model

# ML-based Prediction
def ml_predict_ebd(model, wheel_speeds, weight_distribution, traction_levels):
    """
    Use the trained model to predict brake forces.
    """
    input_data = np.array(wheel_speeds + weight_distribution + traction_levels).reshape(1, -1)
    predicted = model.predict(input_data)[0]

    # Normalize to 100%
    total = sum(predicted)
    predicted = [(f / total) * 100 for f in predicted]
    return predicted


# Visualization

def visualize_brake_distribution(brake_forces):
    wheels = ['Front Left', 'Front Right', 'Rear Left', 'Rear Right']
    plt.bar(wheels, brake_forces, color='skyblue')
    plt.title("Predicted Brake Force Distribution (%)")
    plt.ylabel("Brake Force (%)")
    plt.ylim(0, 50)
    plt.show()



# Step 6: Full Pipeline

if __name__ == "__main__":
    print("🚗 Generating synthetic data...")
    data = generate_synthetic_data(8000)

    print("🤖 Training ML model...")
    model = train_ebd_model(data)

    # Simulated input scenario
    test_wheel_speeds = [60, 58, 61, 59]
    test_weight_distribution = [300, 300, 400, 400]
    test_traction_levels = [0.9, 0.85, 0.95, 0.95]

    print("\n⚙️  Predicting intelligent brake distribution...")
    predicted_forces = ml_predict_ebd(
        model, test_wheel_speeds, test_weight_distribution, test_traction_levels
    )

    # Display of output
    wheels = ['Front Left', 'Front Right', 'Rear Left', 'Rear Right']
    for i, force in enumerate(predicted_forces):
        print(f"{wheels[i]}: {force:.2f}% brake force")

    visualize_brake_distribution(predicted_forces)
