# Import necessary libraries
import streamlit as st
import pickle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import plotly.express as px
import seaborn as sns
import plotly.graph_objects as go


# Suppress warnings
import warnings
warnings.filterwarnings("ignore")

# Load the categorical model (Classification)
@st.cache_resource
def load_cat_model():
    with open('calibrated_RF_model.pkl', 'rb') as f:
        return pickle.load(f)

# Load the MAPIE model (Confidence Intervals)
@st.cache_resource
def load_mapie_model():
    with open('mapie.pickle', 'rb') as f:
        return pickle.load(f)

# Load the regression model
@st.cache_resource
def load_regression_model():
    with open('reg3.pickle', 'rb') as f:
        return pickle.load(f)

# Load the SHAP explainer
@st.cache_resource
def load_shap_explainer():
    with open("shap.pickle", "rb") as f:
        return pickle.load(f)

# Load models once and reuse them
cat = load_cat_model()
mapie = load_mapie_model()
reg = load_regression_model()
explainer = load_shap_explainer()

# Center the title and subheader using Markdown and HTML
st.markdown("<h1 style='text-align: center;'>Post-Graduate Salary Predictor</h1>", unsafe_allow_html=True)
st.markdown("<h3 style='text-align: center;'>A Machine Learning Application</h3>", unsafe_allow_html=True)

#Image and description
st.image('money_pic.jpg', width=600)
st.write('**Utilize our advanced Machine Learning application to predict your post-graduate Salary 💵**')

st.markdown(
    """
    <style>
        [data-testid="stSidebar"] {
            background-color: #154734; /* Change this to any color you want */
        }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <style>
        [data-testid="stSidebar"] {
            color: #D3D3D3; /* Change text color */
        }
        [data-testid="stSidebar"] * {
            color: #D3D3D3 !important; /* Ensure all sidebar elements are affected */
        }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <style>
        /* Change sidebar text color to whiteish gray */
        [data-testid="stSidebar"] {
            color: #D3D3D3; 
        }
        [data-testid="stSidebar"] * {
            color: #D3D3D3 !important;
        }

        /* Change all titles (headers) to Cal Poly green */
        h1, h2, h3, h4, h5, h6 {
            color: #154734 !important;
        }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <style>

        /* Buttons - Cal Poly Green with Gold Hover */
        .stButton>button {
            background-color: #154734 !important;
            color: white !important;
            border-radius: 8px !important;
            border: 3px solid #C69214 !important;
        }
        .stButton>button:hover {
            background-color: #C69214 !important;
            color: black !important;
        }

    </style>
    """,

    unsafe_allow_html=True
)

# Sidebar for app title and disclaimer
st.sidebar.image('calpoly-logo-reversed.svg', width = 280)
st.sidebar.header("Salary Predictions Application")
st.sidebar.write(
    "**⚠️ Disclaimer:**\n"
    "This salary prediction model is based on data from the National Survey of College Graduates ( [NSCG](https://www.census.gov/programs-surveys/nscg.html) ) (2003–2019). "
    "Predictions are derived from historical trends and should not be considered guarantees of future earnings.\n\n"
    "**Limitations:**\n"
    "- The model reflects past data and may not account for future economic changes.\n"
    "- Predictions are influenced by dataset biases and completeness.\n"
    "- This tool is for informational purposes only and should not replace professional financial advice.\n\n"
    "**Credit:**\n"
    "- This application was Created by Sam Chacon and Dr. Puneet Agarwal, developed as part of the Cal Poly San Luis Obispo Engineering Management Masters Program.\n"


)



# Main content
st.title("Salary Prediction Tool 💸")
df = pd.read_csv('df_v5.csv')



st.write('Enter the details manually using the form below:')

with st.form(key='user_form'):
    
    # Grouped Sections with Expanders
    with st.expander("🎓 **Education Information**", expanded=True):
        bsdgn = st.number_input("**Number of Bachelor's or Higher Degrees**", min_value=0, max_value=5, value=1, help="Enter the number of Bachelor's or higher degrees obtained.")
        dgrdg = st.selectbox("**Highest Degree Group**", ['Bachelors', 'Masters', 'Doctorate','Professional'], help="Select the highest degree group achieved.")
        eddad = st.selectbox("**Father’s / Parent's Education Level**", [
                'Less than high school completed',
                'High school diploma or equivalent',
                'Some college, vocational, or trade school (including 2-year degrees)',
                'Bachelors degree (e.g. BS, BA, AB)',
                'Masters degree (e.g. MS, MA, MBA)',
                'Doctorate (e.g. PhD, DSc, EdD, etc.)',
                'Professional degree (e.g. JD, LLB, MD, DDS, etc.)',
                'Not applicable',
                'None'
        ], help="Select the highest education level completed by your father or parent.")
        edmom = st.selectbox("**Mother’s / Parent's Education Level**", [
                'Less than high school completed',
                'High school diploma or equivalent',
                'Some college, vocational, or trade school (including 2-year degrees)',
                'Bachelors degree (e.g. BS, BA, AB)',
                'Masters degree (e.g. MS, MA, MBA)',
                'Doctorate (e.g. PhD, DSc, EdD, etc.)',
                'Professional degree (e.g. JD, LLB, MD, DDS, etc.)',
                'Not applicable',
                'None'
        ], help="Select the highest education level completed by your mother or parent.")

    # Define the mapping function
    def map_state_to_region(state):
        # Dictionary mapping states to region names
        state_to_region = {
            "Maine": "New England", "New Hampshire": "New England", "Vermont": "New England", "Massachusetts": "New England", "Rhode Island": "New England", "Connecticut": "New England",
            "New York": "Middle Atlantic", "New Jersey": "Middle Atlantic", "Pennsylvania": "Middle Atlantic",
            "Ohio": "East North Central", "Indiana": "East North Central", "Illinois": "East North Central", "Michigan": "East North Central", "Wisconsin": "East North Central",
            "Missouri": "West North Central", "North Dakota": "West North Central", "South Dakota": "West North Central", "Nebraska": "West North Central", "Kansas": "West North Central", "Iowa": "West North Central", "Minnesota": "West North Central",
            "Delaware": "South Atlantic", "Maryland": "South Atlantic", "Virginia": "South Atlantic", "West Virginia": "South Atlantic", "North Carolina": "South Atlantic", "South Carolina": "South Atlantic", 
            "Georgia": "South Atlantic", "Florida": "South Atlantic",
            "Kentucky": "East South Central", "Tennessee": "East South Central", "Alabama": "East South Central", "Mississippi": "East South Central",
            "Arkansas": "West South Central", "Louisiana": "West South Central", "Oklahoma": "West South Central", "Texas": "West South Central",
            "Montana": "Mountain", "Wyoming": "Mountain", "Idaho": "Mountain", "Colorado": "Mountain", "New Mexico": "Mountain", "Arizona": "Mountain", "Utah": "Mountain", "Nevada": "Mountain",
            "Washington": "Pacific and US Territories", "Oregon": "Pacific and US Territories", "California": "Pacific and US Territories", "Alaska": "Pacific and US Territories", "Hawaii": "Pacific and US Territories"
        }
        return state_to_region.get(state, "Unknown")  # Return region or "Unknown" if not found

    with st.expander("💼 **Employment Details**"):
        state = st.selectbox("**Select your State**", [
            'Alabama', 'Alaska', 'Arizona', 'Arkansas', 'California', 'Colorado', 'Connecticut', 'Delaware', 'Florida',
            'Georgia', 'Hawaii', 'Idaho', 'Illinois', 'Indiana', 'Iowa', 'Kansas', 'Kentucky', 'Louisiana', 'Maine',
            'Maryland', 'Massachusetts', 'Michigan', 'Minnesota', 'Mississippi', 'Missouri', 'Montana', 'Nebraska', 
            'Nevada', 'New Hampshire', 'New Jersey', 'New Mexico', 'New York', 'North Carolina', 'North Dakota', 'Ohio',
            'Oklahoma', 'Oregon', 'Pennsylvania', 'Rhode Island', 'South Carolina', 'South Dakota', 'Tennessee', 'Texas',
            'Utah', 'Vermont', 'Virginia', 'Washington', 'West Virginia', 'Wisconsin', 'Wyoming'
        ], help="Select the state you plan on working in.")

        emrg = map_state_to_region(state)

        emsecsm = st.selectbox("**Employer Sector**", ['Government', 'Educational Institution', 'Business/Industry'], help="Select the sector your desired employer belongs to.")

        emsecdt = st.selectbox("**Employer Sub-Sector**", [
            'State/Local government','Federal government', '2-yr coll/pre-college institutions',
            '4-yr coll/univ; med schl; univ. res. inst.','Bus/Ind, non-profit','Bus/Ind, for-profit',
            'Bus/Ind, self-employed, not-incorporated'
        ], help="Select your desired employer's detailed sector.")


        emtp = st.selectbox("**Employer Type**", [
            'Private for-profit (non-educational institution)',
            'Private non-profit (non-educational institution)',
            'Local government (non-educational institution)',
            'State government (non-educational institution)',
            'U.S. government (non-educational institution)',
            'U.S. military (non-educational institution)',
            'Elementary, middle, or secondary school',
            '2-year college, junior college, or technical institute',
            '4-year college or university',
            'University research institute',
            'Medical school',
            'Other (Educational Institution)',
            'Self-employed, not incorporated (non-educational institution)',
            'Self-employed, incorporated (non-educational institution)',
            'Other (non-educational institution)'
            
        ], help="Select the type of your desired employer.")

        emsize = st.selectbox("**Size of Employer**", [
            '10 or fewer employees', '11-24 employees', '25-99 employees',
            '100-499 employees', '500-999 employees', '1000-4999 employees',
            '5000-24999 employees', '25000+ employees'
        ], help="Select the size of your employer based on employee count.")


    with st.expander("📊 **Work Characteristics**"):
        wapri = st.selectbox("Primary Work Activity", [
        'Accounting, finance, contracts',
        'Applied research - study to gain scientific knowledge for practical needs',
        'Basic research - study to gain scientific knowledge for its own sake',
        'Computer applications, programming, systems development',
        'Design of equipment, processes, structures, models',
        'Development - using research knowledge to produce materials, devices',
        'Human Resources - recruiting, personnel development, training',
        'Managing or supervising people or projects',
        'Other work activity',
        'Production, operations, maintenance (e.g., chip production)',
        'Prof. services (healthcare, financial services, legal services, etc.)',
        'Quality or productivity management',
        'Sales, purchasing, marketing',
        'Teaching'
        ], help = "Select the primary work activity you plan on doing at your job.")


        supwk = st.radio("**Supervisory Role**", ['Y', 'N'], help="Do you have a supervisory role in your principal job?")
        mgrnat = st.radio("**Requires Bachelors Technical Expertise (STEM)?**", ['Y', 'N'], help="Does your job require technical expertise at the Bachelor's level or higher in STEM?")
        mgrsoc = st.radio("**Requires Bachelors Social Science Expertise?**", ['Y', 'N'], help="Does your job require expertise in Social Sciences at the Bachelor's level or higher?")
        mgroth = st.radio("**Requires Bachelors Other Expertise (Bussiness)?**", ['Y', 'N'], help="Does your job require expertise in other areas like Business at the Bachelor's level or higher?")

    with st.expander("🧑‍🤝‍🧑 **Demographic Information**"):
        age = st.number_input("**Enter your age**", min_value=18, max_value=30, value=22, help="Age must be between 18-30.")
        gender = st.radio("**Gender**", ['F', 'M'], help="Select the gender option that best describes you. If you do not identify with these options, please select the closest match.")
        race = st.selectbox("**Race**", [
            'American Indian/Alaska Native ONLY',  
            'Asian ONLY',  
            'Black ONLY',  
            'Multiple Race',  
            'Native Hawaiian/Other Pacific Islander ONLY',  
            'White ONLY'  
        ], help="Select the race option that best describes you. If you do not identify with these options, please select the closest match.")
        racethm = st.selectbox("**Ethnicity Classification**", [
            'American Indian/Alaska Native, non-Hispanic ONLY', 
            'Asian, non-Hispanic ONLY', 'Black, non-Hispanic ONLY', 
            'Hispanic, any race', 'Multiple Race, non-Hispanic', 
            'Non-Hispanic Native Hawaiian/Other Pacific Islander ONLY', 
            'White, non-Hispanic ONLY' 
        ], help="Select the ethnicity option that best describes you. If you do not identify with these options, please select the closest match.")

    with st.expander("📚 **Professional Development**"):
        prmbr = st.number_input("**Number of Professional Society Memberships**", min_value=0, max_value=50, value=0, help="Enter the number of professional societies or organizations you are a member of. This includes any memberships related to your profession or field of study.")
        promtgi = st.radio("Attended Professional Meetings?", ['Y', 'N'], help="Indicate whether you have attended any professional meetings, conferences, or workshops in the past year. Select 'Y' for yes and 'N' for no.")

    with st.expander("⌛ **Experience & Work Hours**"):
        tsd = st.number_input("**Years Since Degree**", min_value=0, max_value=3, value=0, help="Enter the number of years since you obtained your degree. This helps understand how much professional experience you have after graduation.")
        hrswk = st.number_input("**Weekly Working Hours**", min_value=0, max_value=100, value=40, help="Indicate the average number of hours you work per week. This can include both full-time and part-time work hours.")

    with st.expander("🏫 **Degree Institution Details**"):
        bacarn = st.selectbox("**Carnegie Classification of Degree Institution**", [
            'Comprehensive I',  
            'Comprehensive II',  
            'Research University I',  
            'Research University II',  
            'Doctorate Granting I',  
            'Doctorate Granting II',  
            'Liberal Arts I',  
            'Liberal Arts II',  
            'Medical Schools',  
            'Engineering Schools',  
            'Health Professional Schools',  
            'Two-Year Institutions',  
            'Tribal Institutions',  
            'None'  
        ], help=(
            "The Carnegie Classification categorizes U.S. colleges and universities based on their degree offerings, research activity, and other characteristics:\n\n"
            "- **Comprehensive I (Cal Poly SLO)**: Offer a broad range of undergraduate and graduate programs with applied research. \n"
            "- **Comprehensive II**: Offer undergraduate and graduate programs, though smaller and less research-intensive.\n"
            "- **Research University I**: Top-tier research institutions with high levels of research activity.\n"
            "- **Research University II**: Significant research activity, though slightly lower than Research University I.\n"
            "- **Doctorate Granting I**: Institutions primarily focused on awarding doctoral degrees.\n"
            "- **Doctorate Granting II**: Similar to Doctorate Granting I, but with lower research activity.\n"
            "- **Liberal Arts I**: Focus on undergraduate education in the liberal arts and sciences.\n"
            "- **Liberal Arts II**: Smaller liberal arts institutions with a similar focus on undergraduate education.\n"
            "- **Medical Schools**: Institutions specializing in training medical professionals (MD, DO, etc.).\n"
            "- **Engineering Schools**: Institutions focusing on engineering disciplines and applied research.\n"
            "- **Health Professional Schools**: Institutions providing education in healthcare fields like nursing and pharmacy.\n"
            "- **Two-Year Institutions**: Community colleges offering associate degrees and certificates.\n"
            "- **Tribal Institutions**: Colleges serving Native American populations with a focus on cultural and community education.\n"
            "- **None**: When the institution does not fall under any of the classifications above."
        ))
        degree_group = st.selectbox("**Degree Specialization**", [
            'Agricultural and Environmental Sciences', 
            'Architecture and Design', 
            'Biological and Life Sciences', 
            'Business and Management', 
            'Communication and Journalism', 
            'Computer Science and IT', 
            'Education and Teaching', 
            'Engineering', 
            'General/Interdisciplinary', 
            'Health and Medical Sciences', 
            'History and Archaeology', 
            'Humanities and Liberal Arts', 
            'Law and Legal Studies', 
            'Mathematics and Statistics', 
            'Performing and Visual Arts', 
            'Philosophy, Religion, and Theology', 
            'Physical Education and Sports', 
            'Physical Sciences', 
            'Psychology and Counseling', 
            'Public Affairs and Services', 
            'Social Sciences'
        ], help="Select the category of your degree specialization. Choose the option that best represents your field of study.")

    with st.expander("✅ **Prediction Output**"):    
        alpha = st.slider("**Select a confidence level for prediction:**", min_value=0.50, max_value=1.0, value=0.80, step=0.01, help="Adjust the slider to select the confidence level for the prediction intervals. A higher value means the prediction is more confident, but it also will be less specific.")
        # Slider for selecting the number of top features to display
        slider_value = st.slider("**Select number of important model features to display**", 0, 140, 5, 5, help="Choose how many important features you want to display from the model. This helps highlight the most influential factors for the prediction.")
    submit_button = st.form_submit_button('**Submit**')

if submit_button:
    st.success("Form Successfully Submitted!")

else: st.warning("Please Fill Out User Form.")

alpha = 1-alpha

# Submit button


feature_mapping_1 = {
    "AGE" : "Age",
    "BSDGN": "Number of Bachelor's or Higher Degrees",
    "DGRDG": "Highest Degree Type",
    "EDDAD": "Father's Education Level",
    "EDMOM": "Mother's Education Level",
    "EMRG": "Region Code for Employer",
    "EMSECDT": "Employer Sector (Detailed)",
    "EMSECSM": "Employer Sector (Summary)",
    "EMTP": "Employer Type (Educational Institution Considered)",
    "GENDER": "Gender",
    "MGRNAT": "Job Requires Technical Expertise at Bachelor's Level or Higher: STEM",
    "MGRSOC": "Job Requires Technical Expertise at Bachelor's Level or Higher: Social Sciences",
    "PRMBR": "Number of Professional Society Memberships",
    "PROMTGI": "Attended Professional Meetings in Past Year",
    "RACE": "Race",
    "SUPWK": "Supervised Others in Principal Job",
    "WAPRI": "Work Activity with Most Hours in Principal Job",
    "BACARN": "Carnegie Classification for First Bachelor's Degree",
    "EMSIZE": "Employer Size",
    "MGROTH": "Job Requires Technical Expertise at Bachelor's Level or Higher: Business / Health",
    "RACETHM": "Race/Ethnicity",
    "time_since_degree": "Time Since Latest Degree",
    "HRSWK": "Hours Worked Per Week in Principal Job",
    "Degree Group": "Degree Category"
}


if submit_button:
    user_data = pd.DataFrame({
        "AGE" : [age],
        "BSDGN": [bsdgn],
        "DGRDG": [dgrdg],
        "EDDAD": [eddad],
        "EDMOM": [edmom],
        "EMRG": [emrg],
        "EMSECDT": [emsecdt],
        "EMSECSM": [emsecsm],
        "EMTP": [emtp],
        "GENDER": [gender],
        "MGRNAT": [mgrnat],
        "MGRSOC": [mgrsoc],
        "PRMBR": [prmbr],
        "PROMTGI": [promtgi],
        "RACE": [race],
        "SUPWK": [supwk],
        "WAPRI": [wapri],
        "BACARN": [bacarn],
        "EMSIZE": [emsize],
        "MGROTH": [mgroth],
        "RACETHM": [racethm],
        "time_since_degree": [tsd],
        "HRSWK": [hrswk],
        "Degree Group": [degree_group]
    })


    explainer = load_shap_explainer()

    # Perform one-hot encoding
    test_data_pred_encoded = pd.get_dummies(user_data, drop_first=False)

    # Step 4: Align columns with training data
    train_data = pd.read_csv('df_v5.csv')  
    train_data = train_data.drop(columns=['Salary_Bucket', 'INFLATION_ADJUSTED_SALARY', 'DGRYR'], errors='ignore')
    train_data_encoded = pd.get_dummies(train_data, drop_first=False)

    test_data_pred_encoded = test_data_pred_encoded.reindex(columns=train_data_encoded.columns, fill_value=0)
    test_data_pred_encoded = test_data_pred_encoded.astype(train_data_encoded.dtypes, errors='ignore')

    # Step 6: Predict salary bucket + get probabilities
    predictions_proba = cat.predict_proba(test_data_pred_encoded)

    # Convert to DataFrame with correct column names
    bucket_proba_df = pd.DataFrame(predictions_proba, columns=[
        "Probability_Bucket_0", "Probability_Bucket_1", "Probability_Bucket_2"])
    bucket_proba_df["Predicted_Salary_Bucket"] = cat.predict(test_data_pred_encoded)

    # Add missing probability columns (in case model expects them)
    for col in ["Probability_Bucket_0", "Probability_Bucket_1", "Probability_Bucket_2"]:
        if col not in bucket_proba_df:
            bucket_proba_df[col] = 0  # Default to 0 if missing

    # Step 8: Combine test features with salary bucket probabilities
    regression_features = pd.concat([test_data_pred_encoded.reset_index(drop=True), bucket_proba_df.reset_index(drop=True)], axis=1)
    regression_features = regression_features.reindex(columns=reg.feature_names_in_, fill_value=0)

    # Predict with confidence intervals
    predictions, intervals = mapie.predict(regression_features, alpha=alpha)

    # Extract final salary prediction
    pred_value = round(predictions[0], 0)
    lower_limit = max(0, float(intervals[0][0]))
    upper_limit = max(0, float(intervals[0][1]))

    # Display prediction results
    st.write("## Predicting Salary ...")
    st.metric(label="Predicted Salary", value=f"${pred_value:,.0f}")

    from matplotlib.ticker import FuncFormatter
    
    # Function to format the x-axis labels as currency
    def currency_format(x, pos):
        return f"${x:,.0f}"

    # Function to create the horizontal salary range plot
    def display_salary_range(pred_value, lower_limit, upper_limit):
        fig, ax = plt.subplots(figsize=(8,2))

        # Plot the confidence interval as a thick horizontal line
        ax.hlines(1, lower_limit, upper_limit, color='blue', linewidth=8, label="Confidence Interval")

        # Add a shorter vertical dash (half the previous length) at the predicted salary
        ax.vlines(pred_value, 0.97, 1.03, color='red', linewidth=3, label="Predicted Salary")
    
        # Labels for values
        ax.text(lower_limit, 1.02, f"${lower_limit:,.0f}", ha='center', fontsize=10, color='blue')
        ax.text(upper_limit, 1.02, f"${upper_limit:,.0f}", ha='center', fontsize=10, color='blue')
        ax.text(pred_value, 1.05, f"${pred_value:,.0f}", ha='center', fontsize=12, color='red', fontweight='bold')

            # Formatting
        ax.set_yticks([])  # Hide y-axis
        ax.set_xlabel("Salary Range")
        ax.set_ylim(0.9, 1.1)  # Add space for clarity
        ax.set_xlim(max(0, lower_limit - 5000), upper_limit + 5000)  # Add space for clarity
        ax.set_title(f'Predicted Salary Range with a {(1-alpha)*100}% Confidence Interval ')

        # Apply custom currency formatting to the x-axis
        ax.xaxis.set_major_formatter(FuncFormatter(currency_format))

        st.pyplot(fig)  # Display in Streamlit


    display_salary_range(pred_value, lower_limit, upper_limit)



    # Drop features not needed for visualization
    drop_features = ["Predicted_Salary_Bucket", "Probability_Bucket_0", "Probability_Bucket_1", "Probability_Bucket_2"]

# Feature Importance Calculation
    importance = reg.feature_importances_
    feature_imp = pd.DataFrame(list(zip(reg.feature_names_in_, importance)), columns=['Feature', 'Importance'])
    feature_imp = feature_imp[~feature_imp['Feature'].isin(drop_features)]
    feature_imp = feature_imp.sort_values('Importance', ascending=False).reset_index(drop=True).head(slider_value)

    # **SHAP Calculation**
    shap_values = explainer(regression_features)

    # Handle Dummy Variable Features for Display
    def map_feature_names(features):
        mapped_names = []
        for feat in features:
            base_feat = feat.split("_")[0]  # Extract the base feature name
            if base_feat in feature_mapping_1:
                mapped_names.append(f"{feature_mapping_1[base_feat]} ({feat.replace(base_feat, '').strip('_')})")
            else:
                mapped_names.append(feat)  # Keep original if no mapping exists
        return mapped_names

    # Map Features for SHAP Display
    filtered_features = [col for col in regression_features.columns if col not in drop_features]
    mapped_feature_names = map_feature_names(filtered_features)

    shap_values_filtered = shap.Explanation(
        values=shap_values.values[:, [regression_features.columns.get_loc(col) for col in filtered_features]],
        base_values=shap_values.base_values,
        data=regression_features[filtered_features].values,
        feature_names=mapped_feature_names  # Use mapped names
    )




    # **Streamlit Tabs for Insights**
    st.subheader("Model Insights")
    tab1, tab2= st.tabs(["**Feature Importance**", "**SHAP Feature Overview**"])


    with tab1:
        st.write('The graph depicts the most influential features of the base Machine Learning Algorithm. Only importance is shown, not if the effect is postive or negative.')

        # Define colors for each section
        section_colors = {
            "Education Information": "#1f77b4",
            "Employment Details": "#ff7f0e",
            "Work Characteristics": "#2ca02c",
            "Demographic Information": "#d62728",
            "Professional Development": "#9467bd",
            "Experience & Work Hours": "#8c564b",
            "Degree Institution Details": "#e377c2"
        }

        # Map each feature to its corresponding section
        feature_section_mapping = {
            "AGE" : "Demographic Information",
            "BSDGN": "Education Information",
            "DGRDG": "Education Information",
            "EDDAD": "Education Information",
            "EDMOM": "Education Information",
            "EMRG": "Employment Details",
            "EMSECDT": "Employment Details",
            "EMSECSM": "Employment Details",
            "EMTP": "Employment Details",
            "GENDER": "Demographic Information",
            "MGRNAT": "Work Characteristics",
            "MGRSOC": "Work Characteristics",
            "PRMBR": "Professional Development",
            "PROMTGI": "Professional Development",
            "RACE": "Demographic Information",
            "SUPWK": "Work Characteristics",
            "WAPRI": "Work Characteristics",
            "BACARN": "Degree Institution Details",
            "EMSIZE": "Employment Details",
            "MGROTH": "Work Characteristics",
            "RACETHM": "Demographic Information",
            "time_since_degree": "Experience & Work Hours",
            "HRSWK": "Experience & Work Hours",
            "Degree Group": "Degree Institution Details"
        }

        # --- Updated Utility Functions ---

        def get_base_feature(feat):
            for key in feature_section_mapping:
                if feat == key or feat.startswith(f"{key}_"):
                    return key
            return None

        def map_feature_names(features):
            mapped_names = []
            for feat in features:
                for key in feature_mapping_1:
                    if feat == key or feat.startswith(f"{key}_"):
                        suffix = feat[len(key):].strip("_")
                        readable = feature_mapping_1[key]
                        mapped_names.append(f"{readable} ({suffix})" if suffix else readable)
                        break
                else:
                    mapped_names.append(feat)  # fallback
            return mapped_names

        # --- Sort feature importance ---
        feature_importance = reg.feature_importances_
        sorted_indices = np.argsort(feature_importance)[::-1]

        sorted_feature_names = [regression_features.columns[i] for i in sorted_indices]
        sorted_feature_importance = feature_importance[sorted_indices]

        # Filter and apply slider limit
        filtered_features = [feat for feat in sorted_feature_names if feat not in drop_features][:slider_value]
        filtered_importance = [imp for feat, imp in zip(sorted_feature_names, sorted_feature_importance) if feat not in drop_features][:slider_value]

        # Map display names
        mapped_feature_names = map_feature_names(filtered_features)

        # Assign section colors using base feature logic
        feature_colors = [
            section_colors.get(feature_section_mapping.get(get_base_feature(feat), "Prediction Output"), "#7f7f7f")
            for feat in filtered_features
        ]

        # Build DataFrame
        feature_importance_df = pd.DataFrame({
            "Feature": mapped_feature_names,
            "Importance": filtered_importance,
            "Color": feature_colors
        })

        # Plot Feature Importance
        fig = px.bar(
            feature_importance_df,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Feature Importance",
            labels={"Feature": "Feature", "Importance": "Importance"},
            color="Color",
            color_discrete_map="identity"
        )

        # Add section legend (custom dummy traces)
        legend_data = pd.DataFrame({
            "Section": list(section_colors.keys()),
            "Color": list(section_colors.values())
        })

        for _, row in legend_data.iterrows():
            fig.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    marker=dict(color=row["Color"], size=10),
                    legendgroup=row["Section"],
                    name=row["Section"],
                    showlegend=True
                )
            )

        # Customize layout
        fig.update_layout(
            title=dict(font=dict(size=30)),
            legend=dict(
                x=0,
                y=2,
                xanchor="left",
                yanchor="top",
                bgcolor="rgba(255, 255, 255, 0.7)",
                bordercolor="Black",
                borderwidth=1
            )
        )

        st.plotly_chart(fig, use_container_width=True)


    with tab2:
        st.subheader("SHAP Feature Overview")
        st.write(
            "This plot shows the average global impact of each feature on salary prediction, sorted by overall importance ")

        # Filter out dropped features
        filtered_features = [col for col in regression_features.columns if col not in drop_features]

        # Get instance to explain (e.g., first row)
        instance = regression_features.iloc[0]

        # Map feature names
        mapped_feature_names = map_feature_names(filtered_features)

        # SHAP calculation
        shap_values = explainer(regression_features)

        shap_values_filtered = shap.Explanation(
            values=shap_values.values[:, [regression_features.columns.get_loc(col) for col in filtered_features]],
            base_values=shap_values.base_values,
            data=regression_features[filtered_features].values,
            feature_names=mapped_feature_names
        )

        # Get prediction values
        target_value = predictions
        base_value = shap_values_filtered.base_values[0]
        remaining_shap_values = shap_values_filtered.values
        sum_shap_values = np.sum(remaining_shap_values, axis=1)
        prediction_difference = target_value - base_value

        # Normalize SHAP values
        normalized_shap_values = remaining_shap_values * (prediction_difference / sum_shap_values[:, np.newaxis])
        shap_values_filtered.values = normalized_shap_values

        # Mean SHAP values
        mean_shap_values = normalized_shap_values.mean(axis=0)
        sorted_indices = np.argsort(np.abs(mean_shap_values))[::-1]
        sorted_mean_shap_values = mean_shap_values[sorted_indices]

        # Get raw feature names (unmapped)
        sorted_features_raw = [filtered_features[i] for i in sorted_indices]

        # Include feature values in labels: "Feature Name (value)"
        sorted_feature_labels = [
            f"{map_feature_names([feature])[0]} ({instance[feature]})"
            for feature in sorted_features_raw
        ]

        # Split into positive and negative
        positive_features = [f for f, v in zip(sorted_feature_labels, sorted_mean_shap_values) if v > 0]
        positive_values = [v for v in sorted_mean_shap_values if v > 0]

        negative_features = [f for f, v in zip(sorted_feature_labels, sorted_mean_shap_values) if v < 0]
        negative_values = [v for v in sorted_mean_shap_values if v < 0]

        # Limit to top N
        top_pos_idx = np.argsort(positive_values)[::-1][:slider_value]
        top_neg_idx = np.argsort(negative_values)[:slider_value]

        top_pos_features = [positive_features[i] for i in top_pos_idx]
        top_pos_vals = [positive_values[i] for i in top_pos_idx]

        top_neg_features = [negative_features[i] for i in top_neg_idx]
        top_neg_vals = [negative_values[i] for i in top_neg_idx]

        # Format function
        def format_currency(val):
            return f"${val:,.0f}" if val >= 0 else f"-${abs(val):,.0f}"

        # Positive SHAP table
        st.write("### Positive Feature Impact")
        pos_df = pd.DataFrame({
            "Feature (Value)": top_pos_features,
            "Average SHAP Impact": top_pos_vals
        })
        st.dataframe(
            pos_df.style
            .background_gradient(axis=0, cmap="Greens")
            .format({"Average SHAP Impact": format_currency})
            .set_table_styles([{'selector': 'thead th', 'props': [('text-align', 'center')]}]),
            use_container_width=True
        )

        # Negative SHAP table
        st.write("### Negative Feature Impact")
        neg_df = pd.DataFrame({
            "Feature (Value)": top_neg_features,
            "Average SHAP Impact": top_neg_vals
        })
        st.dataframe(
            neg_df.style
            .background_gradient(axis=0, cmap="Reds_r")
            .format({"Average SHAP Impact": format_currency})
            .set_table_styles([{'selector': 'thead th', 'props': [('text-align', 'center')]}]),
            use_container_width=True
        )



# prediction_app.py