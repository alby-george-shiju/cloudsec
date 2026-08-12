import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE # The secret to accuracy
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping

# 1. Load & Clean
df = pd.read_csv('train.csv')
df = df.fillna(df.median(numeric_only=True))

features = [f'X_{i}' for i in range(1, 16)]
X = df[features].values
y = df['MALICIOUS_OFFENSE'].values

# 2. SMOTE - Create synthetic 'Safe' cases to match 'Hacks'
# This is much more accurate than just deleting data
smote = SMOTE(random_state=42)
X_balanced, y_balanced = smote.fit_resample(X, y)

# 3. Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_balanced)

# 4. Reshape for LSTM
X_reshaped = X_scaled.reshape((X_scaled.shape[0], 1, 15))

# 5. Split
X_train, X_test, y_train, y_test = train_test_split(X_reshaped, y_balanced, test_size=0.2, random_state=42)

# 6. Improved Model Architecture
model = Sequential([
    LSTM(128, input_shape=(1, 15), return_sequences=True),
    BatchNormalization(), # Prevents the model from "getting stuck"
    Dropout(0.3),
    LSTM(64),
    BatchNormalization(),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# 7. Train with EarlyStopping (Stops when accuracy is highest)
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

model.fit(
    X_train, y_train, 
    epochs=100, 
    batch_size=64, 
    validation_data=(X_test, y_test),
    callbacks=[early_stop],
    verbose=1
)

# 8. Save
model.save('incident_model.h5')
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)