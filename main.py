import mysql.connector
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
# connect to MySQL
conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password="Bsnm@2006",
    database="movie_ml"
)

# SQL query
query = "SELECT title, overview, genres FROM movies"

# convert SQL result to pandas dataframe
movies = pd.read_sql(query, conn)

print(movies.head())


movies['tags'] = movies['overview'] + " " + movies['genres']

cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(movies['tags']).toarray()

similarity = cosine_similarity(vectors)
def recommend(movie):
    movie_index = movies[movies['title'] == movie].index[0]
    distances = similarity[movie_index]

    movie_list = sorted(list(enumerate(distances)),
                        reverse=True,
                        key=lambda x: x[1])[1:6]

    print("\nRecommended Movies:\n")

    for i in movie_list:
        print(movies.iloc[i[0]].title)
movie_name = input("Enter movie name: ")
recommend(movie_name)