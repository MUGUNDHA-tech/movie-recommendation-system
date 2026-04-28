import streamlit as st
import mysql.connector
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------------
# Page configuration
# -------------------------------
st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)

# -------------------------------
# Database connection
# -------------------------------
conn = mysql.connector.connect(
    host="localhost",
    user="root",   # use your working username
    password="Bsnm@2006",   # replace with your real password
    database="movie_ml"
)

# -------------------------------
# Load data from MySQL
# -------------------------------
query = "SELECT title, overview, genres FROM movies"
movies = pd.read_sql(query, conn)

movies = movies[['title', 'overview', 'genres']]
movies.dropna(inplace=True)

# Combine text fields
movies['tags'] = movies['overview'] + " " + movies['genres']

# Vectorization
tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
vectors = tfidf.fit_transform(movies['tags']).toarray()

# Similarity calculation
similarity = cosine_similarity(vectors)

# -------------------------------
# Recommendation function
# -------------------------------
def recommend(movie):
    if movie not in movies['title'].values:
        return []

    movie_index = movies[movies['title'] == movie].index[0]
    distances = similarity[movie_index]

    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommended_movies = []
    for i in movies_list:
        recommended_movies.append(movies.iloc[i[0]].title)

    return recommended_movies



# -------------------------------
# Main Title
# -------------------------------
st.title("🎬 Movie Recommendation System")
st.markdown("Get similar movie recommendations based on **genre** and **story description**.")

# -------------------------------
# Movie selection
# -------------------------------
movie_list = movies['title'].tolist()
selected_movie = st.selectbox("Choose a movie", movie_list)

# Show selected movie details
selected_data = movies[movies['title'] == selected_movie].iloc[0]

st.subheader("📌 Selected Movie Details")

col1, col2 = st.columns([1, 2])

with col1:
    st.info(f"**Title:** {selected_data['title']}")
    st.success(f"**Genre:** {selected_data['genres']}")

with col2:
    st.write("**Overview:**")
    st.write(selected_data['overview'])

# -------------------------------
# Recommendation button
# -------------------------------
if st.button("🎥 Recommend Movies"):
    results = recommend(selected_movie)

    st.subheader("✨ Recommended Movies")

    if results:
        for idx, movie in enumerate(results, start=1):
            st.container()
            st.success(f"{idx}. {movie}")
    else:
        st.error("No recommendations found.")