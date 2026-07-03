import streamlit as st
from neighbor import recommend_recipes, create_user_vector, generate_meal_plan, data, feature_matrix, tfidf_vectorizer, label_encoders, scaler

# Extract unique ingredients from dataset
ingredients_list = sorted(set(', '.join(data['ingredients_name']).split(', ')))

# App title
st.title("Recipe Recommendation System & Meal Planner")

# Sidebar for user inputs 
st.sidebar.header("Input Preferences 🔍")

# Ingredient selection with dropdown search
selected_ingredients = st.sidebar.multiselect(
    "Select Ingredients", ingredients_list, help="Start typing an ingredient and select from the list"
)

# Display selected ingredients as comma-separated values
ingredients = ", ".join(selected_ingredients)
st.sidebar.text_area("Selected Ingredients", ingredients, disabled=True)

# Other user preferences
cuisine = st.sidebar.selectbox("Select Cuisine", label_encoders['cuisine'].classes_)
course = st.sidebar.selectbox("Select Course", label_encoders['course'].classes_)
diet = st.sidebar.selectbox("Select Diet", label_encoders['diet'].classes_)

# Button to get recommendations
if st.sidebar.button("Get Recommendations"):
    user_input = {
        "ingredients": ingredients,
        "cuisine": cuisine,
        "course": course,
        "diet": diet,
        "prep_time": 0,
        "cook_time": 0,
    }
    user_vector = create_user_vector(user_input, tfidf_vectorizer, label_encoders, scaler)
    
    # Get recommendations
    recommendations = recommend_recipes(user_vector, feature_matrix, data, user_input, k=5)
    st.session_state.recommendations = recommendations  # Store recommendations in session state

    st.header("Recommended Recipes 🍽")
    if not recommendations.empty:
        for _, row in recommendations.iterrows():
            recipe_ingredients = set(row['ingredients_name'].split(', '))
            user_ingredients = set(selected_ingredients)
            matching_ingredients = recipe_ingredients.intersection(user_ingredients)
            missing_ingredients = recipe_ingredients - user_ingredients
            
            st.subheader(f"{row['name']} ")
            st.markdown(f"""
            - *Cuisine:* {label_encoders['cuisine'].inverse_transform([int(row['cuisine'])])[0]}
            - *Course:* {label_encoders['course'].inverse_transform([int(row['course'])])[0]}
            - *Diet:* {label_encoders['diet'].inverse_transform([int(row['diet'])])[0]}
            - ⏳ *Prep Time:* {row['original_prep_time']} mins
            - 🍳 *Cook Time:* {row['original_cook_time']} mins
            - ✅ *Matching Ingredients:* {', '.join(matching_ingredients) if matching_ingredients else 'None'}
            - ❗ *Additional Ingredients Required:* {', '.join(missing_ingredients) if missing_ingredients else 'None'}
            - 📜 *Instructions:* {row['instructions']}
            """)
    else:
        st.warning("⚠ No recommendations found! Please check your input.")

    if len(selected_ingredients) < 5:
        st.info("💡 Tip: Add more ingredients to improve results!")

# Meal Planning Feature
st.sidebar.header("Meal Planner 🗓")
days = st.sidebar.number_input("Number of Days", min_value=1, max_value=7, value=1, step=1)
meals_per_day = st.sidebar.number_input("Meals per Day", min_value=1, max_value=5, value=1, step=1)

if st.sidebar.button("Generate Meal Plan"):
    if "recommendations" not in st.session_state or st.session_state.recommendations.empty:
        st.warning("⚠ Please get recommendations first before generating a meal plan.")
    else:
        meal_plan = generate_meal_plan(
            int(days), 
            int(meals_per_day), 
            st.session_state.recommendations  # Pass recommendations directly
        )

        st.header("Your Meal Plan 🥗")
        if meal_plan:
            for day, meals in meal_plan.items():
                st.subheader(f"Day {day}")
                for meal in meals:
                    st.markdown(f"""
                    ### {meal['name']}
                    - *Cuisine:* {meal['cuisine']}
                    - *Course:* {meal['course']}
                    - *Diet:* {meal['diet']}
                    - ⏳ *Prep Time:* {meal['prep_time']} mins
                    - 🍳 *Cook Time:* {meal['cook_time']} mins
                    - ✅ *Ingredients:* {meal['ingredients']}
                    - 📜 *Instructions:* {meal['instructions']}
                    """)
        else:
            st.warning("⚠ No suitable meal plan could be generated. Try adjusting your input!")
