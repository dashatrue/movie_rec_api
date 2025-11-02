import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

# Загружаем данные
movies = pd.read_csv('dataset/movies.csv')
ratings = pd.read_csv('dataset/ratings.csv')

# Делим на train/test
train, test = train_test_split(ratings, test_size=0.2, random_state=42)

# Уникальные ID
user_ids = ratings["userId"].unique().astype(str)
movie_ids = ratings["movieId"].unique().astype(str)

# Lookup-таблицы
user_vocabulary = tf.keras.layers.StringLookup(vocabulary=user_ids, mask_token=None)
movie_vocabulary = tf.keras.layers.StringLookup(vocabulary=movie_ids, mask_token=None)

# Создаем tf.data с входами и меткой (rating)
train_ds = tf.data.Dataset.from_tensor_slices((
    {
        "user_id": train.userId.astype(str).values,
        "movie_id": train.movieId.astype(str).values,
    },
    train.rating.values
)).batch(8192)

test_ds = tf.data.Dataset.from_tensor_slices((
    {
        "user_id": test.userId.astype(str).values,
        "movie_id": test.movieId.astype(str).values,
    },
    test.rating.values
)).batch(4096)

# Модель
class MovieRecommenderModel(tf.keras.Model):
    def __init__(self, embedding_dim=64):
        super().__init__()
        self.user_embedding = tf.keras.Sequential([
            user_vocabulary,
            tf.keras.layers.Embedding(len(user_ids) + 1, embedding_dim)
        ])
        self.movie_embedding = tf.keras.Sequential([
            movie_vocabulary,
            tf.keras.layers.Embedding(len(movie_ids) + 1, embedding_dim)
        ])
        self.dot = tf.keras.layers.Dot(axes=1)
        self.dense = tf.keras.layers.Dense(1)

    def call(self, inputs):
        user_emb = self.user_embedding(inputs["user_id"])
        movie_emb = self.movie_embedding(inputs["movie_id"])
        dot = self.dot([user_emb, movie_emb])
        return self.dense(dot)

# Компиляция
model = MovieRecommenderModel()
model.compile(optimizer='adam', loss='mse', metrics=['mae'])

# Обучение
model.fit(train_ds, validation_data=test_ds, epochs=5)

# Сохраняем модель
model.save("model/rec_model.keras")