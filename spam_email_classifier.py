import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer   # type: ignore
from tensorflow.keras.preprocessing.sequence import pad_sequences  # type: ignore

data = pd.read_csv("Spam Email Classifier/spam_ham_dataset.csv")

texts = data['text'].astype(str).values
labels = data['label_num'].values

train_texts, test_texts, train_labels, test_labels = train_test_split(
    texts, labels, test_size=0.2, random_state=42
)

vocab_size = 5000
max_length = 100

tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
tokenizer.fit_on_texts(train_texts)

train_sequences = tokenizer.texts_to_sequences(train_texts)
test_sequences = tokenizer.texts_to_sequences(test_texts)

train_padded = pad_sequences(train_sequences, maxlen=max_length, padding='post')
test_padded = pad_sequences(test_sequences, maxlen=max_length, padding='post')

model = tf.keras.Sequential([
    tf.keras.layers.Embedding(vocab_size, 16, input_length=max_length),
    tf.keras.layers.GlobalAveragePooling1D(),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

model.fit(train_padded, train_labels, epochs=10, validation_data=(test_padded, test_labels))

loss, accuracy = model.evaluate(test_padded, test_labels)
print("Test Accuracy:", accuracy)

user_input = input("Enter an email or message: ")

user_seq = tokenizer.texts_to_sequences([user_input])
user_pad = pad_sequences(user_seq, maxlen=max_length, padding='post')
prediction = model.predict(user_pad)[0][0]

if prediction >= 0.75:
    print("This message is likely SPAM.")
else:
    print("This message is likely HAM (not spam).")