import streamlit as st 
import pickle 
import numpy as np 
import pandas as pd 
from sklearn.preprocessing import LabelEncoder, StandardScaler 

# ------------------------------ 
# Page Configuration
# ------------------------------ 
st.set_page_config(
    page_title="Social Media Addiction Predictor",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced CSS for better styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .main-header {
        font-size: 3.5rem;
        font-weight: 700;
        text-align: center;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 1rem;
        text-shadow: 0 4px 8px rgba(102, 126, 234, 0.3);
    }
    
    .subtitle {
        text-align: center;
        font-size: 1.3rem;
        color: #64748b;
        margin-bottom: 3rem;
        font-weight: 400;
    }
    
    .section-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #1e293b;
        margin: 2rem 0 1rem 0;
        padding: 0.5rem 0;
        border-bottom: 3px solid #667eea;
        background: linear-gradient(90deg, rgba(102, 126, 234, 0.1) 0%, transparent 100%);
        padding-left: 1rem;
        border-radius: 5px;
    }
    
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        padding: 2.5rem;
        border-radius: 20px;
        color: white;
        text-align: center;
        margin: 2rem 0;
        box-shadow: 0 20px 40px rgba(102, 126, 234, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    
    .score-description {
        background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
        padding: 2rem;
        border-radius: 15px;
        border-left: 5px solid #667eea;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
        transition: transform 0.2s ease;
    }
    
    .score-description:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.15);
    }
    
    .level-badge {
        display: inline-block;
        padding: 0.5rem 1.5rem;
        border-radius: 25px;
        font-weight: 600;
        margin-right: 1rem;
        font-size: 0.95rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .level-1-2 { 
        background: linear-gradient(135deg, #dcfce7, #bbf7d0); 
        color: #166534; 
        border: 1px solid #86efac;
    }
    .level-3-4 { 
        background: linear-gradient(135deg, #fef3c7, #fde68a); 
        color: #92400e; 
        border: 1px solid #fbbf24;
    }
    .level-5-6 { 
        background: linear-gradient(135deg, #fecaca, #fca5a5); 
        color: #991b1b; 
        border: 1px solid #f87171;
    }
    .level-7-9 { 
        background: linear-gradient(135deg, #ddd6fe, #c4b5fd); 
        color: #5b21b6; 
        border: 1px solid #a78bfa;
    }
    
    .info-card {
        background: linear-gradient(135deg, #e0f2fe 0%, #f0f9ff 100%);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 4px solid #0ea5e9;
        margin: 1rem 0;
        box-shadow: 0 2px 8px rgba(14, 165, 233, 0.1);
    }
    
    .tips-card {
        background: linear-gradient(135deg, #ecfdf5 0%, #f0fdf4 100%);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 4px solid #10b981;
        margin: 1rem 0;
        box-shadow: 0 2px 8px rgba(16, 185, 129, 0.1);
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        font-size: 1.1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.4);
    }
    
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.1);
        border-top: 4px solid #667eea;
        transition: transform 0.2s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.15);
    }
    
    .footer {
        margin-top: 3rem;
        padding: 2rem;
        background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
        border-radius: 15px;
        text-align: center;
        border-top: 3px solid #667eea;
    }
</style>
""", unsafe_allow_html=True)

# ------------------------------ 
# Load model 
# ------------------------------ 
@st.cache_resource
def load_model():
    try:
        with open("addiction_model.pkl", "rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        st.error("Model file 'addiction_model.pkl' not found. Please ensure the file exists.")
        st.stop()

model = load_model()

# ------------------------------ 
# Setup encoders & scaler (must match training) 
# ------------------------------ 
@st.cache_resource
def setup_encoders():
    country_encoder = LabelEncoder()
    gender_encoder = LabelEncoder()
    acad_encoder = LabelEncoder()
    platform_encoder = LabelEncoder()
    affects_encoder = LabelEncoder()
    relationship_encoder = LabelEncoder()
    
    # All countries from the CSV
    countries = [
        "Bangladesh", "India", "USA", "UK", "Canada", "Australia", "Germany", 
        "Brazil", "Japan", "South Korea", "France", "Spain", "Italy", "Mexico", 
        "Russia", "China", "Netherlands", "Sweden", "Norway", "Denmark", 
        "Switzerland", "Austria", "Portugal", "Greece", "Ireland", "New Zealand", 
        "Singapore", "Malaysia", "Thailand", "Vietnam", "Philippines", "Indonesia", 
        "Taiwan", "Hong Kong", "Turkey", "Israel", "UAE", "Egypt", "Morocco", 
        "South Africa", "Nigeria", "Kenya", "Ghana", "Argentina", "Chile", 
        "Colombia", "Peru", "Venezuela", "Ecuador", "Uruguay", "Paraguay", 
        "Bolivia", "Costa Rica", "Panama", "Jamaica", "Trinidad", "Bahamas", 
        "Iceland", "Finland", "Poland", "Romania", "Hungary", "Czech Republic", 
        "Slovakia", "Croatia", "Serbia", "Slovenia", "Bulgaria", "Estonia", 
        "Latvia", "Lithuania", "Ukraine", "Moldova", "Belarus", "Kazakhstan", 
        "Uzbekistan", "Kyrgyzstan", "Tajikistan", "Armenia", "Georgia", 
        "Azerbaijan", "Cyprus", "Malta", "Luxembourg", "Monaco", "Andorra", 
        "San Marino", "Vatican City", "Liechtenstein", "Montenegro", "Albania", 
        "North Macedonia", "Kosovo", "Bosnia", "Qatar", "Kuwait", "Bahrain", 
        "Oman", "Jordan", "Lebanon", "Iraq", "Yemen", "Syria", "Afghanistan", 
        "Pakistan", "Nepal", "Bhutan", "Sri Lanka", "Maldives"
    ]
    
    # All platforms from the CSV
    platforms = [
        "Instagram", "Twitter", "TikTok", "YouTube", "Facebook", "LinkedIn", 
        "Snapchat", "LINE", "KakaoTalk", "VKontakte", "WeChat", "WhatsApp"
    ]
    
    # Fit encoders with possible categories (same as training data)
    country_encoder.fit(countries)
    gender_encoder.fit(["Male", "Female"])
    acad_encoder.fit(["High School", "Undergraduate", "Graduate"])
    platform_encoder.fit(platforms)
    affects_encoder.fit(["Yes", "No"])
    relationship_encoder.fit(["Single", "In Relationship", "Complicated"])
    
    return (country_encoder, gender_encoder, acad_encoder, 
            platform_encoder, affects_encoder, relationship_encoder)

(country_encoder, gender_encoder, acad_encoder, 
 platform_encoder, affects_encoder, relationship_encoder) = setup_encoders()

scaler = StandardScaler()

# Feature order (must match training)
feature_order = [
    'Age', 'Gender', 'Academic_Level', 'Country', 'Avg_Daily_Usage_Hours',
    'Most_Used_Platform', 'Affects_Academic_Performance', 'Sleep_Hours_Per_Night',
    'Mental_Health_Score', 'Relationship_Status', 'Conflicts_Over_Social_Media'
]

# All countries and platforms from CSV
countries_list = [
    "Bangladesh", "India", "USA", "UK", "Canada", "Australia", "Germany", 
    "Brazil", "Japan", "South Korea", "France", "Spain", "Italy", "Mexico", 
    "Russia", "China", "Netherlands", "Sweden", "Norway", "Denmark", 
    "Switzerland", "Austria", "Portugal", "Greece", "Ireland", "New Zealand", 
    "Singapore", "Malaysia", "Thailand", "Vietnam", "Philippines", "Indonesia", 
    "Taiwan", "Hong Kong", "Turkey", "Israel", "UAE", "Egypt", "Morocco", 
    "South Africa", "Nigeria", "Kenya", "Ghana", "Argentina", "Chile", 
    "Colombia", "Peru", "Venezuela", "Ecuador", "Uruguay", "Paraguay", 
    "Bolivia", "Costa Rica", "Panama", "Jamaica", "Trinidad", "Bahamas", 
    "Iceland", "Finland", "Poland", "Romania", "Hungary", "Czech Republic", 
    "Slovakia", "Croatia", "Serbia", "Slovenia", "Bulgaria", "Estonia", 
    "Latvia", "Lithuania", "Ukraine", "Moldova", "Belarus", "Kazakhstan", 
    "Uzbekistan", "Kyrgyzstan", "Tajikistan", "Armenia", "Georgia", 
    "Azerbaijan", "Cyprus", "Malta", "Luxembourg", "Monaco", "Andorra", 
    "San Marino", "Vatican City", "Liechtenstein", "Montenegro", "Albania", 
    "North Macedonia", "Kosovo", "Bosnia", "Qatar", "Kuwait", "Bahrain", 
    "Oman", "Jordan", "Lebanon", "Iraq", "Yemen", "Syria", "Afghanistan", 
    "Pakistan", "Nepal", "Bhutan", "Sri Lanka", "Maldives"
]

platforms_list = [
    "Instagram", "Twitter", "TikTok", "YouTube", "Facebook", "LinkedIn", 
    "Snapchat", "LINE", "KakaoTalk", "VKontakte", "WeChat", "WhatsApp"
]

# ------------------------------ 
# Addiction Score Descriptions
# ------------------------------ 
def get_addiction_description(score):
    descriptions = {
        1: {
            "level": "Minimal Risk",
            "description": "You have excellent control over your social media usage. Your digital habits are healthy and well-balanced.",
            "recommendations": "Keep maintaining your current healthy habits. You're setting a great example!",
            "color": "level-1-2"
        },
        2: {
            "level": "Low Risk", 
            "description": "You maintain good control over social media with minimal signs of problematic usage. Very healthy digital lifestyle.",
            "recommendations": "Continue your balanced approach. Consider helping others develop similar healthy habits.",
            "color": "level-1-2"
        },
        3: {
            "level": "Mild Concern",
            "description": "You show some early signs of social media dependency, but it's still manageable with awareness.",
            "recommendations": "Start monitoring your usage time. Consider setting daily limits and taking regular digital breaks.",
            "color": "level-3-4"
        },
        4: {
            "level": "Moderate Concern",
            "description": "Your social media usage is starting to impact your daily routine. Time to implement some boundaries.",
            "recommendations": "Set specific times for social media use. Try the 20-20-20 rule and engage in more offline activities.",
            "color": "level-3-4"
        },
        5: {
            "level": "Moderate Risk",
            "description": "You're showing clear signs of social media addiction that may be affecting your academic performance and sleep.",
            "recommendations": "Consider a digital detox. Use app timers, remove apps from your home screen, and seek support if needed.",
            "color": "level-5-6"
        },
        6: {
            "level": "High Risk",
            "description": "Social media addiction is significantly impacting your life, relationships, and well-being.",
            "recommendations": "Strongly consider professional help. Implement strict usage controls and focus on real-world activities.",
            "color": "level-5-6"
        },
        7: {
            "level": "Severe Risk",
            "description": "You're experiencing severe social media addiction with major impacts on your mental health and daily functioning.",
            "recommendations": "Seek professional counseling immediately. Consider a complete social media break and focus on recovery.",
            "color": "level-7-9"
        },
        8: {
            "level": "Critical Risk",
            "description": "Critical level of social media addiction severely disrupting your life, academics, and relationships.",
            "recommendations": "Urgent intervention needed. Please consult a mental health professional and consider intensive support programs.",
            "color": "level-7-9"
        },
        9: {
            "level": "Extreme Risk",
            "description": "Extreme social media addiction with severe consequences for all aspects of your life and well-being.",
            "recommendations": "Immediate professional intervention required. This level requires comprehensive treatment and support.",
            "color": "level-7-9"
        }
    }
    return descriptions.get(score, descriptions[5])  # Default to moderate risk if score not found

# ------------------------------ 
# Streamlit UI 
# ------------------------------ 

# Header
st.markdown('<h1 class="main-header">📱 Social Media Addiction Assessment</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Understand your digital wellness and get personalized recommendations</p>', unsafe_allow_html=True)

# Create main layout
col1, col2 = st.columns([2.5, 1.5])

with col1:
    st.markdown('<h3 class="section-header">👤 Personal Information</h3>', unsafe_allow_html=True)
    
    # Personal info in three sub-columns for better organization
    pcol1, pcol2, pcol3 = st.columns(3)
    with pcol1:
        age = st.number_input("🎂 Age", min_value=10, max_value=40, value=20, help="Your current age")
        gender = st.selectbox("👤 Gender", ["Male", "Female"])
        
    with pcol2:
        acad_level = st.selectbox("🎓 Academic Level", ["High School", "Undergraduate", "Graduate"])
        country = st.selectbox("🌍 Country", countries_list, index=countries_list.index("USA"))
        
    with pcol3:
        relationship = st.selectbox("💕 Relationship Status", ["Single", "In Relationship", "Complicated"])
        mental_score = st.slider("🧠 Mental Health Score (1-10)", min_value=1, max_value=10, value=5, 
                                help="Rate your overall mental health (1=Poor, 10=Excellent)")

    st.markdown('<h3 class="section-header">📱 Social Media Usage Patterns</h3>', unsafe_allow_html=True)
    
    # Usage info in three sub-columns
    ucol1, ucol2, ucol3 = st.columns(3)
    with ucol1:
        daily_usage = st.slider("⏱️ Daily Usage (hours)", min_value=0.0, max_value=12.0, value=3.0, step=0.5,
                               help="Average hours spent on social media per day")
        platform = st.selectbox("📺 Most Used Platform", platforms_list)
        
    with ucol2:
        affects = st.radio("📚 Affects Academic Performance?", ["Yes", "No"], 
                          help="Does social media usage impact your studies?")
        sleep = st.slider("😴 Sleep Hours Per Night", min_value=0.0, max_value=12.0, value=7.0, step=0.5,
                         help="Average sleep hours per night")
        
    with ucol3:
        conflicts = st.slider("⚡ Conflicts Over Social Media (0-10)", min_value=0, max_value=10, value=2, 
                             help="How often do you have conflicts due to social media usage? (0=Never, 10=Always)")

with col2:
    st.markdown('<div class="info-card">', unsafe_allow_html=True)
    st.markdown("### 📊 Assessment Guide")
    st.markdown("""
    **Scoring Levels:**
    
    🟢 **1-2:** Minimal/Low Risk
    - Healthy digital habits
    
    🟡 **3-4:** Mild/Moderate Concern  
    - Some early warning signs
    
    🟠 **5-6:** Moderate/High Risk
    - Clear impact on daily life
    
    🔴 **7-9:** Severe/Critical Risk
    - Urgent intervention needed
    """)
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('<div class="tips-card">', unsafe_allow_html=True)
    st.markdown("### 💡 Digital Wellness Tips")
    st.markdown("""
    **Healthy Habits:**
    - 🕐 Set daily time limits
    - ⏸️ Take regular breaks (20-20-20 rule)
    - 🔕 Use 'Do Not Disturb' modes
    - 🏃‍♂️ Engage in offline activities
    - 🧘‍♀️ Practice mindful usage
    - 📵 Create phone-free zones
    """)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Quick stats
    st.markdown("### 📈 Quick Stats")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Daily Usage", f"{daily_usage} hrs")
        st.markdown('</div>', unsafe_allow_html=True)
    with col_b:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Sleep Hours", f"{sleep} hrs")
        st.markdown('</div>', unsafe_allow_html=True)

# ------------------------------ 
# Prediction 
# ------------------------------ 
st.markdown("---")

# Center the prediction button
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    predict_button = st.button("🎯 Assess My Addiction Level", use_container_width=True, type="primary")

if predict_button:
    with st.spinner("🔍 Analyzing your social media usage patterns..."):
        try:
            # Encode categorical variables
            gender_encoded = gender_encoder.transform([gender])[0]
            acad_level_encoded = acad_encoder.transform([acad_level])[0]
            country_encoded = country_encoder.transform([country])[0]
            platform_encoded = platform_encoder.transform([platform])[0]
            affects_encoded = affects_encoder.transform([affects])[0]
            relationship_encoded = relationship_encoder.transform([relationship])[0]
            
            # Prepare input
            input_data = pd.DataFrame([[
                age, gender_encoded, acad_level_encoded, country_encoded,
                daily_usage, platform_encoded, affects_encoded,
                sleep, mental_score, relationship_encoded, conflicts
            ]], columns=feature_order)
            
            # Scale numerical columns
            num_cols = ['Age', 'Avg_Daily_Usage_Hours', 'Sleep_Hours_Per_Night']
            input_data[num_cols] = scaler.fit_transform(input_data[num_cols])
            
            # Predict
            prediction = int(model.predict(input_data)[0])
            
            # Get description
            desc_info = get_addiction_description(prediction)
            
            # Display results with enhanced styling
            st.markdown(f"""
            <div class="prediction-box">
                <h2>🎯 Your Addiction Score: {prediction}/9</h2>
                <h3><span class="level-badge {desc_info['color']}">{desc_info['level']}</span></h3>
            </div>
            """, unsafe_allow_html=True)
            
            # Detailed results in two columns
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown(f"""
                <div class="score-description">
                    <h4>📝 Assessment Summary</h4>
                    <p>{desc_info['description']}</p>
                </div>
                """, unsafe_allow_html=True)
                
            with col2:
                st.markdown(f"""
                <div class="score-description">
                    <h4>💪 Personalized Recommendations</h4>
                    <p>{desc_info['recommendations']}</p>
                </div>
                """, unsafe_allow_html=True)
            
            # Risk-based alerts
            if prediction >= 7:
                st.error("🚨 **Critical Alert:** Your assessment indicates severe social media addiction. Please consider seeking professional help immediately.")
                st.markdown("""
                **Crisis Resources:**
                - 🆘 National Suicide Prevention Lifeline: 988
                - 💬 Crisis Text Line: Text HOME to 741741
                - 🔍 Psychology Today: Find a therapist near you
                - 🏥 Contact your local mental health services
                """)
            elif prediction >= 5:
                st.warning("⚠️ **Important Notice:** Your usage patterns suggest moderate to high risk. Consider consulting with a mental health professional or digital wellness counselor.")
            elif prediction >= 3:
                st.info("ℹ️ **Helpful Tip:** Implementing some digital wellness strategies could help maintain healthy usage patterns.")
            else:
                st.success("✅ **Excellent!** You're maintaining healthy digital habits. Keep up the good work!")
                
            # Additional insights based on user inputs
            st.markdown("### 🔍 Additional Insights")
            insights_col1, insights_col2 = st.columns(2)
            
            with insights_col1:
                if daily_usage > 6:
                    st.warning(f"⚠️ Your daily usage of {daily_usage} hours is quite high. Consider gradual reduction.")
                elif daily_usage < 2:
                    st.success(f"✅ Your daily usage of {daily_usage} hours is well-controlled.")
                
                if sleep < 6:
                    st.warning("😴 Low sleep hours may be impacting your well-being. Prioritize rest.")
                elif sleep >= 7:
                    st.success("😊 Good sleep habits support overall digital wellness.")
            
            with insights_col2:
                if affects == "Yes":
                    st.warning("📚 Social media is affecting your academic performance. Consider usage limits during study time.")
                
                if conflicts >= 5:
                    st.warning("⚡ High conflict levels suggest social media may be straining relationships.")
                    
        except Exception as e:
            st.error(f"❌ An error occurred during assessment: {str(e)}")
            st.info("Please check that all fields are filled correctly and try again.")

# Enhanced Footer
st.markdown('<div class="footer">', unsafe_allow_html=True)
st.markdown("""
### 📱 Important Disclaimer

This digital wellness assessment tool is designed for educational and self-reflection purposes only. 
It should not replace professional medical advice, diagnosis, or treatment. 

**If you're experiencing severe symptoms or distress, please:**
- Consult with a qualified mental health professional
- Contact your healthcare provider
- Reach out to crisis support services if needed

**Remember:** Seeking help is a sign of strength, not weakness. Your mental health matters.
""")
st.markdown('</div>', unsafe_allow_html=True)