import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity

# Load and clean dataset
data = pd.read_csv("Cleaned_Food_Recipe.csv")
data.fillna("", inplace=True)

data['prep_time (in mins)'] = pd.to_numeric(data['prep_time (in mins)'], errors='coerce').fillna(0)
data['cook_time (in mins)'] = pd.to_numeric(data['cook_time (in mins)'], errors='coerce').fillna(0)
data['original_prep_time'] = data['prep_time (in mins)']
data['original_cook_time'] = data['cook_time (in mins)']

# TF-IDF Vectorization
tfidf_vectorizer = TfidfVectorizer(max_features=1000, stop_words="english")
ingredients_matrix = tfidf_vectorizer.fit_transform(data['ingredients_name'])

# Encode categorical features
label_encoders = {}
categorical_features = ['cuisine', 'course', 'diet']
for feature in categorical_features:
    le = LabelEncoder()
    data[feature] = data[feature].fillna('Unknown')
    data[feature] = le.fit_transform(data[feature])
    label_encoders[feature] = le

# Normalize numerical features
scaler = MinMaxScaler()
data[['prep_time (in mins)', 'cook_time (in mins)']] = scaler.fit_transform(
    data[['prep_time (in mins)', 'cook_time (in mins)']]
)

categorical_matrix = data[categorical_features].values
numerical_matrix = data[['prep_time (in mins)', 'cook_time (in mins)']].values
feature_matrix = np.hstack([ingredients_matrix.toarray(), categorical_matrix, numerical_matrix])

def create_user_vector(user_input, tfidf_vectorizer, label_encoders, scaler):
    ingredients_vector = tfidf_vectorizer.transform([user_input['ingredients']]).toarray()[0]
    encoded_values = [label_encoders[feature].transform([user_input[feature]])[0] for feature in categorical_features]
    numerical_df = pd.DataFrame([{
        'prep_time (in mins)': user_input['prep_time'],
        'cook_time (in mins)': user_input['cook_time']
    }])
    prep_cook_norm = scaler.transform(numerical_df)[0]
    return np.hstack([ingredients_vector, encoded_values, prep_cook_norm])

def weighted_similarity(user_vector, recipe_vector, alpha=0.65, beta=0.25, gamma=0.1):
    ingredients_similarity = cosine_similarity(
        user_vector[:1000].reshape(1, -1), recipe_vector[:1000].reshape(1, -1))[0][0]
    categorical_similarity = 1 - np.sum(user_vector[1000:1003] != recipe_vector[1000:1003]) / len(categorical_features)
    numerical_similarity = cosine_similarity(
        user_vector[1003:].reshape(1, -1), recipe_vector[1003:].reshape(1, -1))[0][0]
    return alpha * ingredients_similarity + beta * categorical_similarity + gamma * numerical_similarity

def recommend_recipes(user_vector, feature_matrix, data, user_input, k=5):
    scores = [(idx, weighted_similarity(user_vector, recipe_vector)) for idx, recipe_vector in enumerate(feature_matrix)]
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    top_k_indices = [x[0] for x in scores[:k] if x[1] > 0]
    if not top_k_indices:
        top_k_indices = data.sample(k).index.tolist()

    recommendations = data.iloc[top_k_indices].copy()
    recommendations['similarity_score'] = [x[1] for x in scores[:k]] if top_k_indices else [0] * k
    user_ingredients = set(user_input['ingredients'].split(", ")) if user_input['ingredients'] else set()
    for idx, row in recommendations.iterrows():
        recipe_ingredients = set(row['ingredients_name'].split(", ")) if row['ingredients_name'] else set()
        matched_ingredients = user_ingredients.intersection(recipe_ingredients)
        missing_ingredients = recipe_ingredients - user_ingredients
        ingredient_message = f"\u2705 You have: {', '.join(matched_ingredients) if matched_ingredients else 'None'}\n"
        ingredient_message += f"\u274C You need: {', '.join(missing_ingredients) if missing_ingredients else 'None'}"
        recommendations.at[idx, "ingredient_message"] = ingredient_message
    return recommendations

def generate_meal_plan(days, meals_per_day, recommendations):
    if recommendations.empty:
        return {}

    for col in ["cuisine", "course", "diet"]:
        if np.issubdtype(recommendations[col].dtype, np.integer):
            recommendations[col] = label_encoders[col].inverse_transform(recommendations[col])

    available_recipes = recommendations.head(5).to_dict(orient="records")
    meal_plan = {}
    for day in range(1, days + 1):
        daily_meals = np.random.choice(available_recipes, size=min(meals_per_day, len(available_recipes)), replace=False)
        meal_plan[day] = []
        for meal in daily_meals:
            meal_plan[day].append({
                "name": meal["name"],
                "cuisine": meal["cuisine"],
                "course": meal["course"],
                "diet": meal["diet"],
                "prep_time": meal["original_prep_time"],
                "cook_time": meal["original_cook_time"],
                "ingredients": meal["ingredients_name"],
                "instructions": meal["instructions"]
            })
    return meal_plan

__all__ = [
    "recommend_recipes",
    "create_user_vector",
    "generate_meal_plan",
    "data",
    "feature_matrix",
    "tfidf_vectorizer",
    "label_encoders",
    "scaler"
]
