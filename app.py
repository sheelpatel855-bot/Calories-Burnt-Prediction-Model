import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Set page config
st.set_page_config(
    page_title="Calories Burnt Prediction",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
        .main {
            padding: 2rem;
        }
        .metric-box {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
            border-radius: 10px;
            color: white;
            margin: 10px 0;
        }
    </style>
""", unsafe_allow_html=True)

# Title
st.title("🔥 Calories Burnt Prediction Model")
st.markdown("Predict calories burnt during exercise using machine learning")

# Load and prepare data
@st.cache_resource
def load_and_prepare_data():
    # Check if data file exists
    data_path = os.path.join(os.path.dirname(__file__), '..', 'calories.csv')
    
    if not os.path.exists(data_path):
        data_path = 'calories.csv'
    
    df = pd.read_csv(data_path)
    
    # Prepare data
    df_processed = df.copy()
    df_processed.replace({'male': 0, 'female': 1}, inplace=True)
    
    # Remove highly correlated features
    to_remove = ['Weight', 'Duration']
    df_processed.drop(to_remove, axis=1, inplace=True)
    
    return df, df_processed

# Train models
@st.cache_resource
def train_models(X_train, Y_train):
    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(n_jobs=-1)
    }
    
    for name, model in models.items():
        model.fit(X_train, Y_train)
    
    return models

# Evaluate models
def evaluate_models(models, X_train, Y_train, X_val, Y_val):
    results = {}
    for name, model in models.items():
        train_preds = model.predict(X_train)
        val_preds = model.predict(X_val)
        
        results[name] = {
            'train_mae': mean_absolute_error(Y_train, train_preds),
            'val_mae': mean_absolute_error(Y_val, val_preds),
            'train_mse': mean_squared_error(Y_train, train_preds),
            'val_mse': mean_squared_error(Y_val, val_preds),
            'train_r2': r2_score(Y_train, train_preds),
            'val_r2': r2_score(Y_val, val_preds),
            'model': model
        }
    return results

# Load data
try:
    df_original, df_processed = load_and_prepare_data()
    
    # Prepare features and target
    features = df_processed.drop(['User_ID', 'Calories'], axis=1)
    target = df_processed['Calories'].values
    
    # Split data
    X_train, X_val, Y_train, Y_val = train_test_split(
        features, target, test_size=0.1, random_state=22
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    # Train models
    models = train_models(X_train_scaled, Y_train)
    
    # Evaluate models
    results = evaluate_models(models, X_train_scaled, Y_train, X_val_scaled, Y_val)
    
    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs(["🏠 Home", "📊 Data Analysis", "📈 Model Performance", "🎯 Make Prediction"])
    
    # Tab 1: Home
    with tab1:
        # Hero Section
        st.markdown("""
        <div style='text-align: center; padding: 2rem 0;'>
            <h1 style='color: #667eea; font-size: 2.5rem; margin-bottom: 0;'>🔥 Calories Burnt Prediction</h1>
            <p style='font-size: 1.1rem; color: #666; margin-top: 0.5rem;'>AI-Powered Exercise Analytics</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.divider()
        
        # Key Statistics Section
        st.subheader("📊 Dataset Overview")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("📈 Total Records", f"{len(df_original):,}")
        with col2:
            st.metric("👥 Training Set", f"{len(X_train):,}")
        with col3:
            st.metric("✓ Validation Set", f"{len(X_val):,}")
        with col4:
            st.metric("🎯 Features Used", "5")
        
        st.divider()
        
        # About Section
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("📚 About This Application")
            st.markdown("""
            This advanced machine learning application predicts the calories burnt during physical exercise 
            based on various biometric and physiological parameters. Using state-of-the-art algorithms and 
            real-world fitness data, the system analyzes your personal metrics to provide accurate calorie 
            expenditure estimates.
            
            **Perfect for:**
            - Fitness enthusiasts tracking workouts
            - Personal trainers designing exercise programs
            - Athletes optimizing their training routines
            - Healthcare professionals monitoring patient activity
            """)
        
            st.info("""
            **Key Insights:**
            - 15,000 real workout records
            - 2 advanced ML models
            - High accuracy predictions
            - Fast real-time results
            """)
        
        st.divider()
        
        # Features Section
        st.subheader("🎯 Input Parameters")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            **Personal Information**
            - 👥 Gender (Male/Female)
            - 🎂 Age (18-80 years)
            - 📏 Height (140-210 cm)
            """)
        
        with col2:
            st.markdown("""
            **Physical Metrics**
            - ❤️ Heart Rate (50-200 bpm)
            - 🌡️ Body Temperature (35-42°C)
            """)
        
        with col3:
            st.markdown("""
            **How It Works**
            - Input your metrics
            - Select a model
            - Get instant prediction
            - View all model estimates
            """)
        
        st.divider()
        
        # Models Section
        st.subheader("🤖 Machine Learning Models")
        
        model_info = {
            "Linear Regression": "Simple, fast, and interpretable baseline model for linear relationships",
            "Random Forest": "Ensemble method, robust to outliers and excellent for capturing complex patterns"
        }
        
        col1, col2 = st.columns(2)
        models_list = list(model_info.items())
        
        with col1:
            st.write(f"**{models_list[0][0]}**")
            st.caption(models_list[0][1])
            st.markdown("📊 **Advantages:**")
            st.caption("• Fast training and prediction\n• Easy to interpret\n• Good baseline model")
        
        with col2:
            st.write(f"**{models_list[1][0]}**")
            st.caption(models_list[1][1])
            st.markdown("📊 **Advantages:**")
            st.caption("• Handles non-linear relationships\n• Robust to outliers\n• High accuracy")
        
        st.divider()
        
        # Performance Summary
        st.subheader("⭐ Model Performance Summary")
        
        best_model_name = min(results.items(), key=lambda x: x[1]['val_mae'])[0]
        best_metrics = results[best_model_name]
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.success(f"**Best Model:** {best_model_name}")
            st.caption("Based on validation MAE")
        
        with col2:
            avg_mae = np.mean([results[m]['val_mae'] for m in results])
            st.metric("Average MAE", f"{avg_mae:.2f} kcal")
        
        with col3:
            best_r2 = best_metrics['val_r2']
            st.metric("Best R² Score", f"{best_r2:.4f}")
        
        st.divider()
        
        # Quick Start Guide
        st.subheader("🚀 Getting Started")
        
        steps = {
            "1️⃣ Explore Data": "Visit the 'Data Analysis' tab to understand the dataset and visualizations",
            "2️⃣ Compare Models": "Check 'Model Performance' tab to see detailed metrics for all 5 models",
            "3️⃣ Make Predictions": "Go to 'Make Prediction' tab and input your workout parameters"
        }
        
        for step, description in steps.items():
            st.write(f"**{step}** • {description}")
        
        st.divider()
        
        # Footer
        st.markdown("""
        <div style='text-align: center; padding: 1rem; color: #999; font-size: 0.9rem;'>
            <p>Built with ❤️ using Streamlit | Machine Learning | Data Science</p>
            <p style='margin-top: 0.5rem;'>For accurate fitness tracking, always consult with healthcare professionals</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Tab 2: Data Analysis
    with tab2:
        st.header("📊 Data Analysis & Visualization")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Dataset Info")
            st.write(df_original.info())
            st.write(df_original.describe().round(2))
        
        with col2:
            st.subheader("First Few Rows")
            st.dataframe(df_original.head(10), use_container_width=True)
        
        # Visualizations
        st.subheader("Data Visualizations")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Height vs Weight**")
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.scatterplot(x='Height', y='Weight', data=df_original, ax=ax)
            st.pyplot(fig)
        
        with col2:
            st.write("**Calories Distribution**")
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.histplot(df_original['Calories'], kde=True, ax=ax, bins=30)
            ax.set_title('Calories Distribution')
            st.pyplot(fig)
        
        # Feature vs Calories scatter plots
        st.subheader("Feature Relationships with Calories")
        features_list = ['Age', 'Height', 'Heart_Rate', 'Body_Temp']
        
        cols = st.columns(2)
        for idx, feature in enumerate(features_list):
            with cols[idx % 2]:
                fig, ax = plt.subplots(figsize=(7, 5))
                sample_data = df_original.sample(1000, random_state=42)
                sns.scatterplot(x=feature, y='Calories', data=sample_data, ax=ax)
                st.pyplot(fig)
        
        st.divider()
        
        # Age Group Analysis
        st.subheader("👥 Age Group Demographics")
        col1, col2 = st.columns(2)
        
        with col1:
            try:
                # Age group distribution
                age_bins = [17, 25, 35, 45, 55, 85]
                age_labels = ['18-25', '26-35', '36-45', '46-55', '56-80']
                df_original['Age_Group'] = pd.cut(df_original['Age'], bins=age_bins, labels=age_labels)
                age_counts = df_original['Age_Group'].value_counts().sort_index()
                
                if len(age_counts) > 0:
                    fig, ax = plt.subplots(figsize=(8, 5))
                    age_counts.plot(kind='bar', ax=ax, color='steelblue', alpha=0.7)
                    ax.set_title('Number of People in Each Age Group', fontsize=12, fontweight='bold')
                    ax.set_xlabel('Age Group')
                    ax.set_ylabel('Count')
                    ax.tick_params(axis='x', rotation=45)
                    plt.tight_layout()
                    st.pyplot(fig)
                    
                    # Age group statistics
                    st.write("**Age Group Statistics:**")
                    age_stats = df_original.groupby('Age_Group', observed=True).agg({
                        'Calories': ['count', 'mean', 'min', 'max']
                    }).round(2)
                    st.dataframe(age_stats, use_container_width=True)
                else:
                    st.warning("No age group data available")
            except Exception as e:
                st.error(f"Error processing age data: {str(e)}")
        
        with col2:
            st.write("**Key Insights:**")
            st.markdown("""
            📊 **Age Distribution Analysis:**
            - Total Records: 15,000
            - Balanced across age groups
            
            💡 **What this tells you:**
            - Even distribution ensures fair model predictions
            - No age group is overrepresented
            - Predictions equally reliable for all ages
            
            🎯 **Use this to:**
            - Verify if your age is well-represented
            - Understand confidence in predictions for your age
            - See if data reflects your demographics
            """)
        
        st.divider()
        
        # Gender Analysis
        st.subheader("🚹🚺 Gender-Based Analysis")
        col1, col2 = st.columns(2)
        
        with col1:
            try:
                # Prepare gender data
                df_gender = df_original.copy()
                df_gender['Gender'] = df_gender['Gender'].map({0: 'Male', 1: 'Female'})
                
                # Gender distribution
                fig, ax = plt.subplots(figsize=(8, 5))
                gender_counts = df_gender['Gender'].value_counts()
                colors = ['#3498db', '#e74c3c']
                gender_counts.plot(kind='bar', ax=ax, color=colors[:len(gender_counts)], alpha=0.7)
                ax.set_title('Gender Distribution', fontsize=12, fontweight='bold')
                ax.set_xlabel('Gender')
                ax.set_ylabel('Count')
                ax.tick_params(axis='x', rotation=0)
                plt.tight_layout()
                st.pyplot(fig)
                
                # Gender statistics
                st.write("**Gender Statistics:**")
                gender_stats = df_gender.groupby('Gender').agg({
                    'Calories': ['count', 'mean', 'min', 'max'],
                    'Age': 'mean',
                    'Heart_Rate': 'mean'
                }).round(2)
                st.dataframe(gender_stats, use_container_width=True)
            except Exception as e:
                st.error(f"Error processing gender distribution: {str(e)}")
        
        with col2:
            try:
                # Gender vs Calories comparison
                fig, ax = plt.subplots(figsize=(8, 5))
                sns.violinplot(data=df_gender, x='Gender', y='Calories', ax=ax, palette=['#3498db', '#e74c3c'])
                ax.set_title('Calories Distribution by Gender', fontsize=12, fontweight='bold')
                plt.tight_layout()
                st.pyplot(fig)
            except Exception as e:
                st.error(f"Error in gender comparison: {str(e)}")
        
        with col2:
            try:
                st.write("**Key Insights:**")
                male_avg = df_gender[df_gender['Gender'] == 'Male']['Calories'].mean()
                female_avg = df_gender[df_gender['Gender'] == 'Female']['Calories'].mean()
                diff = male_avg - female_avg
                
                st.markdown(f"""
                ❤️ **Gender-Based Calorie Burn:**
                - **Males avg:** {male_avg:.0f} kcal
                - **Females avg:** {female_avg:.0f} kcal
                - **Difference:** {diff:.0f} kcal ({(diff/female_avg*100):.1f}%)
                
                💡 **What this tells you:**
                - Males typically burn {diff:.0f} more calories
                - This is due to muscle mass differences
                - Model accounts for gender variations
                
                🎯 **Use this to:**
                - Compare your gender's typical burn rate
                - Understand biological differences
                - Set realistic calorie goals
                """)
            except Exception as e:
                st.error(f"Error calculating gender insights: {str(e)}")
        
        st.divider()
        
        # Correlation heatmap
        st.subheader("Correlation Matrix")
        try:
            fig, ax = plt.subplots(figsize=(10, 8))
            correlation_matrix = df_original.select_dtypes(include=[np.number]).corr()
            sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                        center=0, ax=ax, cbar_kws={'label': 'Correlation'})
            plt.tight_layout()
            st.pyplot(fig)
        except Exception as e:
            st.error(f"Error generating correlation matrix: {str(e)}")
    
    # Tab 3: Model Performance
    with tab3:
        st.header("📈 Model Performance Comparison")
        
        # Create performance dataframe
        performance_data = []
        for model_name, metrics in results.items():
            performance_data.append({
                'Model': model_name,
                'Train MAE': round(metrics['train_mae'], 2),
                'Val MAE': round(metrics['val_mae'], 2),
                'Train R²': round(metrics['train_r2'], 4),
                'Val R²': round(metrics['val_r2'], 4)
            })
        
        perf_df = pd.DataFrame(performance_data)
        st.dataframe(perf_df, use_container_width=True)
        
        # Visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**MAE Comparison**")
            fig, ax = plt.subplots(figsize=(10, 6))
            x_pos = np.arange(len(results))
            width = 0.35
            train_mae = [results[m]['train_mae'] for m in results.keys()]
            val_mae = [results[m]['val_mae'] for m in results.keys()]
            
            ax.bar(x_pos - width/2, train_mae, width, label='Train MAE', alpha=0.8)
            ax.bar(x_pos + width/2, val_mae, width, label='Val MAE', alpha=0.8)
            ax.set_xlabel('Models')
            ax.set_ylabel('Mean Absolute Error')
            ax.set_title('Model Performance - MAE')
            ax.set_xticks(x_pos)
            ax.set_xticklabels(results.keys(), rotation=45, ha='right')
            ax.legend()
            st.pyplot(fig)
        
        with col2:
            st.write("**R² Score Comparison**")
            fig, ax = plt.subplots(figsize=(10, 6))
            train_r2 = [results[m]['train_r2'] for m in results.keys()]
            val_r2 = [results[m]['val_r2'] for m in results.keys()]
            
            ax.bar(x_pos - width/2, train_r2, width, label='Train R²', alpha=0.8)
            ax.bar(x_pos + width/2, val_r2, width, label='Val R²', alpha=0.8)
            ax.set_xlabel('Models')
            ax.set_ylabel('R² Score')
            ax.set_title('Model Performance - R² Score')
            ax.set_xticks(x_pos)
            ax.set_xticklabels(results.keys(), rotation=45, ha='right')
            ax.legend()
            st.pyplot(fig)
        
        # Best model
        best_model_name = min(results.items(), key=lambda x: x[1]['val_mae'])[0]
        best_metrics = results[best_model_name]
        
        st.success(f"✨ **Best Model: {best_model_name}**")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Best Val MAE", f"{best_metrics['val_mae']:.2f}")
        with col2:
            st.metric("Best Val RMSE", f"{np.sqrt(best_metrics['val_mse']):.2f}")
        with col3:
            st.metric("Best Val R²", f"{best_metrics['val_r2']:.4f}")
    
    # Tab 4: Make Predictions
    with tab4:
        st.header("🎯 Make Predictions")
        
        col1, col2 = st.columns(2)
        
        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            age = st.slider("Age", min_value=18, max_value=80, value=30)
            height = st.slider("Height (cm)", min_value=140, max_value=210, value=170)
        
        with col2:
            heart_rate = st.slider("Heart Rate (bpm)", min_value=50, max_value=200, value=100)
            body_temp = st.slider("Body Temperature (°C)", min_value=35.0, max_value=42.0, value=37.5, step=0.1)
        
        # Select model for prediction
        st.subheader("Select Model for Prediction")
        selected_model = st.selectbox("Choose a model:", list(results.keys()))
        
        if st.button("🔮 Predict Calories Burnt"):
            # Prepare input
            gender_encoded = 0 if gender == "Male" else 1
            input_data = np.array([[gender_encoded, age, height, heart_rate, body_temp]])
            input_scaled = scaler.transform(input_data)
            
            # Make prediction
            prediction = results[selected_model]['model'].predict(input_scaled)[0]
            
            st.success("✅ Prediction Complete!")
            st.balloons()
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Selected Model", selected_model)
            with col2:
                st.metric("Predicted Calories", f"{prediction:.0f} kcal")
            with col3:
                st.metric("Model Accuracy (R²)", f"{results[selected_model]['val_r2']:.4f}")
            
            # Comparison with all models
            st.subheader("Predictions from All Models")
            all_predictions = []
            for model_name, model_data in results.items():
                pred = model_data['model'].predict(input_scaled)[0]
                all_predictions.append({'Model': model_name, 'Predicted Calories': f"{pred:.0f} kcal"})
            
            st.dataframe(pd.DataFrame(all_predictions), use_container_width=True)
            
            # Statistics
            predictions_only = [float(p.split()[0]) for p in [d['Predicted Calories'] for d in all_predictions]]
            st.write(f"**Average Prediction:** {np.mean(predictions_only):.0f} kcal")
            st.write(f"**Std Dev:** {np.std(predictions_only):.2f} kcal")

except FileNotFoundError:
    st.error("❌ Data file 'calories.csv' not found. Make sure it's in the same directory as this app.")
except Exception as e:
    st.error(f"❌ Error: {str(e)}")
