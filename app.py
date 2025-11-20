import streamlit as st
import pandas as pd
import numpy as np
import joblib
import warnings
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings('ignore')

st.set_page_config(page_title="Food Waste Predictor", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
    <style>
    * { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }
    html, body, .stApp { background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%) !important; }
    [data-testid="stAppViewContainer"] { background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%) !important; }
    
    .header-home { background: linear-gradient(135deg, #1565c0 0%, #42a5f5 100%); 
                   padding: 60px 40px; border-radius: 20px; color: white; text-align: center; 
                   box-shadow: 0 8px 30px rgba(21, 101, 192, 0.3); margin-bottom: 40px; }
    .header-home h1 { font-size: 52px; font-weight: 900; margin: 0; letter-spacing: -1px; }
    .header-home p { font-size: 18px; margin-top: 15px; opacity: 0.95; font-weight: 500; }
    
    .stat-box { background: linear-gradient(135deg, #e1f5fe 0%, #b3e5fc 100%); 
                padding: 30px; border-radius: 15px; text-align: center; 
                box-shadow: 0 4px 15px rgba(3, 169, 244, 0.2); border-left: 5px solid #0288d1; }
    .stat-number { font-size: 40px; font-weight: 900; color: #01579b; margin: 0; }
    .stat-label { font-size: 14px; margin-top: 10px; color: #0277bd; font-weight: 600; }
    
    .prediction-header { background: linear-gradient(135deg, #1565c0 0%, #42a5f5 100%); 
                         padding: 40px; border-radius: 20px; color: white; text-align: center; 
                         margin-bottom: 30px; box-shadow: 0 8px 30px rgba(21, 101, 192, 0.2); }
    .prediction-header h1 { font-size: 38px; font-weight: 900; margin: 0; }
    
    .prediction-box { background: linear-gradient(135deg, #e0f2f1 0%, #b2dfdb 100%); 
                      padding: 30px; border-radius: 15px; text-align: center; 
                      margin: 20px 0; border-top: 5px solid #1565c0; 
                      box-shadow: 0 5px 20px rgba(21, 101, 192, 0.15); }
    .pred-value { font-size: 36px; font-weight: 900; color: #1565c0; margin: 10px 0; }
    .pred-label { font-size: 14px; color: #555; font-weight: 600; }
    
    .alert-red { background: linear-gradient(135deg, #ffe5e5 0%, #ffcccc 100%); 
                 color: #8b0000; padding: 20px; border-radius: 12px; 
                 border-left: 5px solid #d32f2f; font-weight: 700; font-size: 18px; }
    .alert-orange { background: linear-gradient(135deg, #fff3e0 0%, #ffe0b2 100%); 
                    color: #e65100; padding: 20px; border-radius: 12px; 
                    border-left: 5px solid #ff9800; font-weight: 700; font-size: 18px; }
    .alert-yellow { background: linear-gradient(135deg, #fffde7 0%, #fff9c4 100%); 
                    color: #745d00; padding: 20px; border-radius: 12px; 
                    border-left: 5px solid #fbc02d; font-weight: 700; font-size: 18px; }
    .alert-green { background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%); 
                   color: #1b5e20; padding: 20px; border-radius: 12px; 
                   border-left: 5px solid #4caf50; font-weight: 700; font-size: 18px; }
    
    .solution-item { background: white; border-left: 5px solid #1565c0; 
                     padding: 25px; margin: 15px 0; border-radius: 10px; 
                     box-shadow: 0 3px 15px rgba(0,0,0,0.08); }
    .solution-num { font-size: 28px; font-weight: 900; color: #1565c0; display: inline-block; 
                    width: 45px; height: 45px; line-height: 45px; text-align: center; 
                    background: #e3f2fd; border-radius: 50%; margin-right: 15px; }
    .solution-text { font-size: 18px; color: #333; line-height: 1.6; font-weight: 500; }
    
    .context-box { background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%); 
                   padding: 25px; border-radius: 15px; border: 2px solid #64b5f6; 
                   margin: 20px 0; box-shadow: 0 4px 15px rgba(21, 101, 192, 0.1); }
    .context-label { font-size: 14px; color: #1565c0; font-weight: 600; margin-bottom: 8px; }
    .context-value { font-size: 24px; font-weight: 800; color: #1565c0; }
    
    .category-highlight { background: linear-gradient(135deg, #e1f5fe 0%, #b3e5fc 100%); 
                          padding: 20px; border-radius: 12px; margin: 15px 0; 
                          border-left: 5px solid #0288d1; box-shadow: 0 3px 15px rgba(2, 136, 209, 0.15); }
    .category-name { font-size: 20px; font-weight: 800; color: #01579b; }
    .category-stat { font-size: 14px; color: #0277bd; margin-top: 8px; font-weight: 600; }
    
    div.stButton > button { 
        font-weight: 700 !important; 
        font-size: 16px !important;
        background: linear-gradient(135deg, #1565c0 0%, #42a5f5 100%) !important;
        color: white !important;
        border: none !important;
        padding: 12px 24px !important;
        border-radius: 8px !important;
        box-shadow: 0 4px 15px rgba(21, 101, 192, 0.3) !important;
        transition: all 0.3s ease !important;
    }
    
    div.stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(21, 101, 192, 0.4) !important;
    }
    
    .chart-container {
        background: white;
        padding: 25px;
        border-radius: 15px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.08);
        margin: 20px 0;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model_and_data():
    try:
        rf_model = joblib.load("food_waste_rf_model.pkl")
        df = pd.read_csv("global_food_wastage_dataset_cleaned.csv")
        gdp_df = pd.read_csv("gdp_2000_2025.csv")
        
        le_country = LabelEncoder()
        le_category = LabelEncoder()
        df['Country_enc'] = le_country.fit_transform(df['Country'])
        df['Food_Category_enc'] = le_category.fit_transform(df['Food Category'])
        
        return rf_model, le_country, le_category, df, gdp_df
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        st.stop()

def get_gdp(gdp_df, country, year):
    year_str = str(int(year))
    try:
        gdp_row = gdp_df[gdp_df['Name of country'].str.lower() == country.lower()]
        if gdp_row.empty:
            gdp_row = gdp_df[gdp_df['Name of country'].str.lower().str.contains(country.lower(), na=False)]
        if gdp_row.empty:
            return None
        if year_str in gdp_df.columns:
            gdp_val = gdp_row[year_str].values[0]
            if pd.notna(gdp_val) and gdp_val != 0:
                return gdp_val
        available_years = sorted([int(col) for col in gdp_row.columns if col.isdigit()])
        if len(available_years) >= 2:
            gdp_values = [gdp_row[str(y)].values[0] if pd.notna(gdp_row[str(y)].values[0]) else None for y in available_years]
            valid_years = [available_years[i] for i in range(len(available_years)) if gdp_values[i] is not None]
            valid_values = [gdp_values[i] for i in range(len(gdp_values)) if gdp_values[i] is not None]
            if len(valid_values) >= 2:
                growth_rates = [(valid_values[i] - valid_values[i-1]) / valid_values[i-1] for i in range(1, len(valid_values)) if valid_values[i-1] != 0]
                if growth_rates:
                    avg_growth = np.mean(growth_rates)
                    predicted_gdp = valid_values[-1] * ((1 + avg_growth) ** (year - valid_years[-1]))
                    return predicted_gdp
    except:
        pass
    return None

def get_alert_level_dynamic(waste_per_capita, loss_per_capita, waste_gdp_ratio, num_inputs):
    score = (waste_per_capita * 0.35) + (loss_per_capita * 0.35) + (waste_gdp_ratio * 0.3)
    adjustment = 1 - (min(num_inputs, 10) / 30)
    adjusted_score = score * adjustment
    if adjusted_score > 180:
        return "RED", "CRITICAL ALERT"
    elif adjusted_score > 90:
        return "ORANGE", "HIGH ALERT"
    elif adjusted_score > 40:
        return "YELLOW", "MODERATE ALERT"
    else:
        return "GREEN", "SAFE LEVEL"

def create_visualizations(pred_df, total_waste, total_loss, num_years):
    """Create dynamic visualizations based on the prediction data"""
    
    # 1. Trend Over Years (if multiple years)
    if num_years > 1:
        yearly_data = pred_df.groupby('Year').agg({
            'Predicted_Waste_Tons': 'sum',
            'Predicted_Loss_Million_USD': 'sum'
        }).reset_index()
        
        fig_trend = go.Figure()
        fig_trend.add_trace(go.Scatter(
            x=yearly_data['Year'],
            y=yearly_data['Predicted_Waste_Tons'],
            mode='lines+markers',
            name='Food Waste',
            line=dict(color='#1565c0', width=3),
            marker=dict(size=8),
            fill='tozeroy',
            fillcolor='rgba(21, 101, 192, 0.1)'
        ))
        
        fig_trend.update_layout(
            title=dict(text='Food Waste Trend Over Years', font=dict(size=20, weight='bold', color='#1565c0')),
            xaxis_title='Year',
            yaxis_title='Total Waste (Tons)',
            template='plotly_white',
            hovermode='x unified',
            height=400,
            margin=dict(l=50, r=50, t=80, b=50)
        )
        st.plotly_chart(fig_trend, use_container_width=True)
    
    # 2. Category Distribution (Pie Chart)
    category_waste = pred_df.groupby('Category')['Predicted_Waste_Tons'].sum().reset_index()
    category_waste = category_waste.sort_values('Predicted_Waste_Tons', ascending=False)
    
    colors = ['#1565c0', '#42a5f5', '#64b5f6', '#90caf9', '#bbdefb', '#e3f2fd']
    
    fig_pie = go.Figure(data=[go.Pie(
        labels=category_waste['Category'],
        values=category_waste['Predicted_Waste_Tons'],
        hole=0.4,
        marker=dict(colors=colors[:len(category_waste)]),
        textinfo='label+percent',
        textposition='outside',
        textfont=dict(size=12, weight='bold')
    )])
    
    fig_pie.update_layout(
        title=dict(text='Waste Distribution by Food Category', font=dict(size=20, weight='bold', color='#1565c0')),
        template='plotly_white',
        height=450,
        showlegend=True,
        margin=dict(l=20, r=20, t=80, b=20)
    )
    st.plotly_chart(fig_pie, use_container_width=True)
    
    # 3. Country Comparison (if multiple countries)
    country_count = pred_df['Country'].nunique()
    if country_count > 1:
        country_data = pred_df.groupby('Country').agg({
            'Predicted_Waste_Tons': 'sum',
            'Predicted_Loss_Million_USD': 'sum'
        }).reset_index().sort_values('Predicted_Waste_Tons', ascending=True)
        
        # Limit to top 10 countries for readability
        if len(country_data) > 10:
            country_data = country_data.tail(10)
        
        fig_country = go.Figure()
        fig_country.add_trace(go.Bar(
            y=country_data['Country'],
            x=country_data['Predicted_Waste_Tons'],
            orientation='h',
            marker=dict(
                color=country_data['Predicted_Waste_Tons'],
                colorscale='Blues',
                showscale=True,
                colorbar=dict(title="Waste (Tons)")
            ),
            text=country_data['Predicted_Waste_Tons'].apply(lambda x: f'{x:,.0f}'),
            textposition='outside',
            textfont=dict(size=11, weight='bold')
        ))
        
        fig_country.update_layout(
            title=dict(text='Food Waste by Country', font=dict(size=20, weight='bold', color='#1565c0')),
            xaxis_title='Total Waste (Tons)',
            yaxis_title='Country',
            template='plotly_white',
            height=max(400, country_count * 40),
            margin=dict(l=150, r=50, t=80, b=50)
        )
        st.plotly_chart(fig_country, use_container_width=True)
    
    # 4. Economic Impact Visualization
    category_loss = pred_df.groupby('Category')['Predicted_Loss_Million_USD'].sum().reset_index()
    category_loss = category_loss.sort_values('Predicted_Loss_Million_USD', ascending=False)
    
    fig_loss = go.Figure()
    fig_loss.add_trace(go.Bar(
        x=category_loss['Category'],
        y=category_loss['Predicted_Loss_Million_USD'],
        marker=dict(
            color=category_loss['Predicted_Loss_Million_USD'],
            colorscale=[[0, '#90caf9'], [0.5, '#42a5f5'], [1, '#1565c0']],
            showscale=False
        ),
        text=category_loss['Predicted_Loss_Million_USD'].apply(lambda x: f'${x:,.1f}M'),
        textposition='outside',
        textfont=dict(size=11, weight='bold')
    ))
    
    fig_loss.update_layout(
        title=dict(text='Economic Loss by Category', font=dict(size=20, weight='bold', color='#1565c0')),
        xaxis_title='Food Category',
        yaxis_title='Economic Loss (Million USD)',
        template='plotly_white',
        height=400,
        margin=dict(l=50, r=50, t=80, b=100),
        xaxis=dict(tickangle=-45)
    )
    st.plotly_chart(fig_loss, use_container_width=True)
    
    # 5. Heatmap for Year-Category analysis (if multiple years and categories)
    if num_years > 1 and len(pred_df['Category'].unique()) > 1:
        heatmap_data = pred_df.pivot_table(
            index='Category',
            columns='Year',
            values='Predicted_Waste_Tons',
            aggfunc='sum'
        ).fillna(0)
        
        fig_heatmap = go.Figure(data=go.Heatmap(
            z=heatmap_data.values,
            x=heatmap_data.columns,
            y=heatmap_data.index,
            colorscale='Blues',
            text=heatmap_data.values,
            texttemplate='%{text:.0f}',
            textfont={"size": 10},
            colorbar=dict(title="Waste (Tons)")
        ))
        
        fig_heatmap.update_layout(
            title=dict(text='Waste Intensity: Year vs Category', font=dict(size=20, weight='bold', color='#1565c0')),
            xaxis_title='Year',
            yaxis_title='Food Category',
            template='plotly_white',
            height=max(400, len(heatmap_data) * 50),
            margin=dict(l=150, r=50, t=80, b=50)
        )
        st.plotly_chart(fig_heatmap, use_container_width=True)

if 'page' not in st.session_state:
    st.session_state.page = 'home'

rf_model, le_country, le_category, df, gdp_df = load_model_and_data()

if st.session_state.page == 'home':
    st.markdown("""
    <div class="header-home">
        <h1>Food Waste Predictor</h1>
        <p>Fighting Food Waste, Saving Resources, Building Sustainability</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("""
        <div class="stat-box">
            <div class="stat-number">1.3B</div>
            <div class="stat-label">Tons Wasted Annually</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="stat-box">
            <div class="stat-number">$940B</div>
            <div class="stat-label">Economic Loss Yearly</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="stat-box">
            <div class="stat-number">10%</div>
            <div class="stat-label">Global GDP Impact</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div class="stat-box">
            <div class="stat-number">17%</div>
            <div class="stat-label">CO₂ Emissions Caused</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        #### Impact of Food Wastage
        
        **Environmental Impact:**
        - Generates 8-10% of global greenhouse gas emissions
        - Wastes 25% of freshwater resources
        - Contributes to deforestation and biodiversity loss
        
        **Economic Impact:**
        - $940 billion lost annually in food waste
        - Supply chain inefficiencies
        - Financial strain on developing nations
        
        **Social Impact:**
        - 828 million people facing hunger
        - Inequality in resource distribution
        """)
    
    with col2:
        st.markdown("""
        #### Why Reduce Food Waste?
        
        **Climate Action:**
        - Cuts emissions equivalent to removing 200 million cars
        - Preserves natural resources
        
        **Sustainable Development:**
        - SDG 2: Zero Hunger
        - SDG 12: Responsible Consumption
        - SDG 13: Climate Action
        - SDG 15: Life on Land
        
        **Economic Benefits:**
        - Improved profitability for businesses
        - Job creation in sustainability sector
        """)
    
    st.markdown("---")
    
    if st.button("Taking a Step Towards Sustainability", key="nav_button", use_container_width=True):
        st.session_state.page = 'predictor'
        st.rerun()

else:
    st.markdown("""
    <div class="prediction-header">
        <h1>Food Waste Predictor</h1>
    </div>
    """, unsafe_allow_html=True)
    
    if st.button("← Back to Home"):
        st.session_state.page = 'home'
        st.rerun()
    
    st.markdown("### Parameters")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        start_year = st.selectbox("Starting Year", range(2000, 2051), index=0)
    
    with col2:
        end_year = st.selectbox("Ending Year", range(2000, 2051), index=50)
    
    with col3:
        st.write("")
        st.write("")
        if start_year > end_year:
            st.error("Start year must be less than or equal to end year")
    
    col1, col2 = st.columns(2)
    
    with col1:
        countries = sorted(df['Country'].unique())
        selected_countries = st.multiselect("Countries", ['All'] + countries, default=['All'])
    
    with col2:
        categories = sorted(df['Food Category'].unique())
        selected_categories = st.multiselect("Food Categories", ['All'] + categories, default=['All'])
    
    if st.button("Predict & Analyze", use_container_width=True, key="predict"):
        if not selected_countries or not selected_categories:
            st.error("Please select at least one country and category")
        else:
            countries_to_use = countries if 'All' in selected_countries else selected_countries
            categories_to_use = categories if 'All' in selected_categories else selected_categories
            
            years_range = range(int(start_year), int(end_year) + 1)
            num_inputs = len(countries_to_use) * len(categories_to_use) * len(list(years_range))
            
            predictions = []
            
            with st.spinner('🔄 Analyzing food waste patterns...'):
                for year in years_range:
                    for country in countries_to_use:
                        for category in categories_to_use:
                            country_data = df[df['Country'] == country]
                            
                            if len(country_data) == 0:
                                continue
                            
                            pop = country_data['Population (Million)'].mean()
                            household_waste = country_data['Household Waste (%)'].mean()
                            economic_loss_baseline = country_data['Economic Loss (Million $)'].mean()
                            
                            try:
                                country_enc = le_country.transform([country])[0]
                                category_enc = le_category.transform([category])[0]
                            except ValueError:
                                continue
                            
                            X_pred = np.array([[year, country_enc, category_enc, pop, household_waste, economic_loss_baseline]])
                            predicted_waste = rf_model.predict(X_pred)[0]
                            
                            waste_loss_ratio = economic_loss_baseline / country_data['Total Waste (Tons)'].mean() if country_data['Total Waste (Tons)'].mean() > 0 else 0.003
                            predicted_loss = predicted_waste * waste_loss_ratio
                            
                            gdp = get_gdp(gdp_df, country, year)
                            gdp_str = "N/A" if gdp is None else f"${gdp:.2f}B"
                            
                            predictions.append({
                                'Year': year,
                                'Country': country,
                                'Category': category,
                                'Predicted_Waste_Tons': max(0, predicted_waste),
                                'Predicted_Loss_Million_USD': max(0, predicted_loss),
                                'Population_Million': pop,
                                'GDP': gdp,
                                'GDP_String': gdp_str
                            })
            
            if predictions:
                pred_df = pd.DataFrame(predictions)
                
                total_waste = pred_df['Predicted_Waste_Tons'].sum()
                total_loss = pred_df['Predicted_Loss_Million_USD'].sum()
                avg_population = pred_df['Population_Million'].mean()
                avg_gdp = pred_df['GDP'].mean()
                num_years = len(list(years_range))
                
                avg_waste_per_capita = total_waste / (avg_population * num_years * len(countries_to_use)) if (avg_population * num_years * len(countries_to_use)) > 0 else 0
                avg_loss_per_capita = total_loss / (avg_population * num_years * len(countries_to_use)) if (avg_population * num_years * len(countries_to_use)) > 0 else 0
                waste_gdp_ratio = (total_loss / (avg_gdp * num_years * len(countries_to_use)) * 100) if avg_gdp and avg_gdp > 0 else 0
                
                alert_color, alert_level = get_alert_level_dynamic(avg_waste_per_capita, avg_loss_per_capita, waste_gdp_ratio, num_inputs)
                
                st.markdown("---")
                st.markdown("### 🎯 Category Insights")
                
                st.markdown(f"""
                <div class="category-highlight">
                    <div class="category-name">🥇 Highest Contributor: {top_category}</div>
                    <div class="category-stat">Waste: {top_category_waste:,.0f} Tons | Share: {(top_category_waste/total_waste*100):.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
                
                if len(categories_to_use) > 1:
                    second_category = category_waste.index[1]
                    second_category_waste = category_waste[second_category]
                    st.markdown(f"""
                    <div class="category-highlight">
                        <div class="category-name">🥈 Secondary Contributor: {second_category}</div>
                        <div class="category-stat">Waste: {second_category_waste:,.0f} Tons | Share: {(second_category_waste/total_waste*100):.1f}%</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("---")
            
                st.markdown("### 📋 Detailed Predictions")
                
                display_df = pred_df.copy()
                display_df['Predicted_Waste_Tons'] = display_df['Predicted_Waste_Tons'].apply(lambda x: f"{x:,.0f}")
                display_df['Predicted_Loss_Million_USD'] = display_df['Predicted_Loss_Million_USD'].apply(lambda x: f"${x:,.2f}M")
                
                st.dataframe(
                    display_df[['Year', 'Country', 'Category', 'Predicted_Waste_Tons', 'Predicted_Loss_Million_USD', 'GDP_String']], 
                    use_container_width=True,
                    hide_index=True
                )
                
                # Download button for data
                st.markdown("---")
                csv = pred_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Full Prediction Data (CSV)",
                    data=csv,
                    file_name=f"food_waste_predictions_{start_year}_{end_year}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            
            else:
                st.warning("⚠️ No data available for the selected parameters. Please adjust your selection.")
                st.markdown("### 📊 Prediction Summary")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.markdown(f"""
                    <div class="prediction-box">
                        <div class="pred-label">Total Food Waste</div>
                        <div class="pred-value">{total_waste:,.0f}</div>
                        <div class="pred-label">Tons</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown(f"""
                    <div class="prediction-box">
                        <div class="pred-label">Economic Loss</div>
                        <div class="pred-value">${total_loss:,.2f}M</div>
                        <div class="pred-label">Million USD</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col3:
                    alert_class = f"alert-{alert_color.lower()}"
                    st.markdown(f"""
                    <div class="prediction-box">
                        <div class="pred-label">Risk Level</div>
                        <div class="pred-value" style="font-size: 24px; color: {'#8b0000' if alert_color == 'RED' else '#e65100' if alert_color == 'ORANGE' else '#745d00' if alert_color == 'YELLOW' else '#1b5e20'};">{alert_level}</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("---")
                st.markdown("### 📈 Interactive Visualizations")
                
                # Create dynamic visualizations
                create_visualizations(pred_df, total_waste, total_loss, num_years)
                
                st.markdown("---")
                st.markdown("### 🌍 Analysis Context")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.markdown(f"""<div class="context-box"><div class="context-label">Countries Analyzed</div><div class="context-value">{len(countries_to_use)}</div></div>""", unsafe_allow_html=True)
                
                with col2:
                    st.markdown(f"""<div class="context-box"><div class="context-label">Years Covered</div><div class="context-value">{num_years}</div></div>""", unsafe_allow_html=True)
                
                with col3:
                    st.markdown(f"""<div class="context-box"><div class="context-label">Data Points</div><div class="context-value">{len(pred_df)}</div></div>""", unsafe_allow_html=True)
                
                category_waste = pred_df.groupby('Category')['Predicted_Waste_Tons'].sum().sort_values(ascending=False)
                top_category = category_waste.index[0]
                top_category_waste = category_waste[top_category]
                
                st.markdown("---")