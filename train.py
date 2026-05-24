import pandas as pd
import pickle
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Bidirectional, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split

# 1. Load Dataset

data = pd.read_csv("data/amazon_reviews.csv")


# 2. Convert Rating → Sentiment

data['sentiment'] = data['rating'].apply(lambda x: 1 if x >= 4 else 0)

texts = data['review']
labels = data['sentiment']


# 3. Tokenization

tokenizer = Tokenizer(num_words=5000, oov_token="<OOV>")
tokenizer.fit_on_texts(texts)

sequences = tokenizer.texts_to_sequences(texts)
padded = pad_sequences(sequences, maxlen=50, padding='post')

# Save tokenizer
with open("models/tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)


# 4. Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    padded, labels, test_size=0.2, random_state=42
)


# 5. Build Model (Improved )

model = Sequential()


model.add(Embedding(input_dim=5000, output_dim=128, input_length=50))

# Bidirectional LSTM
model.add(Bidirectional(LSTM(64)))

# Dropout (prevents overfitting)
model.add(Dropout(0.5))

# Output Layer
model.add(Dense(1, activation='sigmoid'))


# 6. Compile Model

model.compile(
    loss='binary_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)


# 7. Train Model

model.fit(
    X_train,
    y_train,
    epochs=8,
    batch_size=4,
    validation_data=(X_test, y_test)
)


# 8. Evaluate Model

loss, accuracy = model.evaluate(X_test, y_test)
print(f"✅ Test Accuracy: {accuracy:.2f}")


# 9. Save Model

model.save("models/sentiment_model.h5")

print("Model trained and saved successfully!")