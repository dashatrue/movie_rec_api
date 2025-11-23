from fastapi import FastAPI
import tensorflow as tf
import pandas as pd

app = FastAPI()

model = tf.keras.models.load_model("model/rec_model.keras")
movies = pd.read_csv("dataset/movies.csv")
movie_ids = movies["movieId"].astype(str).tolist()

@app.get('/movies')
async def retrieve_movies(movie_id: int):
    return movies.to_dict(orient='records')

@app.get('/recommend/{user_id}')
async def recommend(user_id: int, top_k: int=5):
    user_id = str(user_id)
    movie_tensors = {'user_id': [user_id] * len(movie_ids), 'movie_id': movie_ids}
    predictions = model(movie_tensors).numpy().flatten()

    top_indices = predictions.argsort()[-top_k][::-1]
    recommended = movies.iloc[top_indices][['movieId', 'title']].to_dict(orient='records')

    return {'user_id': user_id, 'recommendations': recommended}

@app.get('/genres')
async def get_genres():
    genres = set()
    for g in movies['genres'].dropna():
        genres.update(g.split('|'))
    return sorted(list(genres))

@app.get('/random')
async def random_movies(n: int = 5):
    sample = movies.sample(n)
    return sample.to_dict(orient='records')