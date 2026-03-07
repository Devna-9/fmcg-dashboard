
import dash
from dash import dcc, html, dash_table, Input, Output, State
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import base64
from io import BytesIO
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import lime
import lime.lime_tabular
from wordcloud import WordCloud
import nltk
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, auc, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from collections import Counter

# Ensure NLTK data is downloaded
nltk.download('stopwords', quiet=True)
nltk.download('vader_lexicon', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True) # Added for POS tagging implicitly used by spacy

# --- 1. CORE STYLING & CONSTANTS ---
PRIMARY_BLUE = '#4a75a7' # A shade of blue
ACCENT_ORANGE = '#e37b00' # A shade of orange

COLORS = px.colors.qualitative.Set2 # Keep for chart elements

BG_LIGHT_BEIGE = '#f5f5dc' # A light cream/beige for general background
CARD_BG_WHITE = '#ffffff' # White for card backgrounds to contrast
TEXT_COLOR_DARK = '#34495e' # Dark text for readability
TEXT_COLOR_LIGHT = '#ecf0f1' # Light text for colored backgrounds

STD_MARGIN = dict(l=5, r=5, t=25, b=5)
BRAND_ICONS = {"B1": "☕ Coffee", "B2": "🍪 Biscuits", "B3": "🧃 Juice", "B4": "🍫 Chocolates", "B5": "🍨 Ice Cream", "B7": "💧 Water"}
categorical_vars_for_rr = ["loyalty", "rewards", "portal", "email", "sms", "call", "Region", "active_last_quarter", "active_last_quarter_B1"]

DASH_STYLE = {
    "main_container": {
        "height": "100vh",
        "width": "100vw",
        "display": "flex",
        "flexDirection": "column",
        "overflow": "hidden",
        "backgroundColor": BG_LIGHT_BEIGE,
        "margin": "0",
        "padding": "0",
        "boxSizing": "border-box",
        "fontFamily": "Arial, sans-serif",
        "color": TEXT_COLOR_DARK
    },

    "tab_panel": {
        "flexGrow": "1",
        "overflow": "hidden",
        "display": "flex",
        "flexDirection": "column",
        "height": "100%",
        "padding": "6px",
        "gap": "6px",
        "backgroundColor": BG_LIGHT_BEIGE
    },

    "row_20": {
        "height": "18%",
        "display": "flex",
        "flexDirection": "row",
        "gap": "6px",
        "boxSizing": "border-box"
    },

    "row_35": {
        "height": "35%",
        "display": "flex",
        "flexDirection": "row",
        "gap": "6px",
        "boxSizing": "border-box"
    },

    "row_40": {
        "height": "41%",
        "display": "flex",
        "flexDirection": "row",
        "gap": "6px",
        "boxSizing": "border-box"
    },

    "row_45": {
        "height": "45%",
        "display": "flex",
        "flexDirection": "row",
        "gap": "6px",
        "boxSizing": "border-box"
    },

    "row_60": {
        "height": "60%",
        "display": "flex",
        "flexDirection": "row",
        "gap": "6px",
        "boxSizing": "border-box"
    },

    "chart_card": {
        "flex": "1",
        "backgroundColor": CARD_BG_WHITE,
        "borderRadius": "6px",
        "border": "1px solid #dee2e6",
        "boxShadow": "0 2px 4px rgba(0,0,0,0.05)",
        "padding": "5px",
        "display": "flex",
        "flexDirection": "column",
        "overflow": "hidden"
    },

    "kpi_card": {
        "flex": "1",
        "borderRadius": "6px",
        "padding": "5px",
        "textAlign": "center",
        "display": "flex",
        "flexDirection": "column",
        "justifyContent": "center",
        "color": TEXT_COLOR_LIGHT
    }
}

# --- 2. BACKEND DATA PREP ---
# Load Datasets
# Assuming these CSV files are available in the deployment environment's /content directory
master_df = pd.read_csv('Final_Master_Data.csv')
transaction_data = pd.read_csv('Transaction data.csv')

with open('74responses.txt', 'r') as f: data_sentiment = pd.DataFrame(f.readlines(), columns=['text'])

# Preprocess sentiment data
import spacy
try:
    nlp = spacy.load('en_core_web_sm')
except OSError:
    print("Downloading spacy model 'en_core_web_sm'...")
    spacy.cli.download('en_core_web_sm')
    nlp = spacy.load('en_core_web_sm')

processed_text_list = []
for text in data_sentiment['text']:
    doc = nlp(text)
    processed_tokens = []
    for token in doc:
        if not token.is_stop and not token.is_punct and not token.is_space:
            processed_tokens.append(f"{token.lemma_}_{token.pos_}")
    processed_text_list.append(" ".join(processed_tokens))
data_sentiment['processed_text'] = processed_text_list

analyzer = SentimentIntensityAnalyzer()
def get_sentiment_scores(text): return analyzer.polarity_scores(text)
data_sentiment['sentiment_scores'] = data_sentiment['text'].apply(get_sentiment_scores)
data_sentiment['compound_sentiment'] = data_sentiment['sentiment_scores'].apply(lambda x: x['compound'])
def categorize_sentiment(score): return 'Positive' if score >= 0.05 else ('Negative' if score <= -0.05 else 'Neutral')
data_sentiment['sentiment_label'] = data_sentiment['compound_sentiment'].apply(categorize_sentiment)

sentiment_counts_df = data_sentiment['sentiment_label'].value_counts().reset_index()
sentiment_counts_df.columns = ['sentiment_label', 'count']

def extract_nouns_adjectives(processed_text_string):
    nouns = []
    adjectives = []
    if isinstance(processed_text_string, str):
        for token_pos in processed_text_string.split():
            parts = token_pos.split('_')
            if len(parts) == 2:
                token, pos = parts
                if pos == 'NOUN': nouns.append(token)
                elif pos == 'ADJ': adjectives.append(token)
    return " ".join(nouns), " ".join(adjectives)

data_sentiment['extracted_nouns'], data_sentiment['extracted_adjectives'] = zip(*data_sentiment['processed_text'].apply(extract_nouns_adjectives))
negative_feedback = data_sentiment[data_sentiment['sentiment_label'] == 'Negative'].copy()
def categorize_product_complaint(text):
    categories = []
    if isinstance(text, str):
        taste_keywords = ['taste_NOUN', 'flavor_NOUN', 'sweetener_NOUN', 'delicious_ADJ', 'tasty_ADJ', 'mocha_NOUN', 'chocolate_NOUN', 'sweet_ADJ', 'chalky_ADJ']
        packaging_keywords = ['packaging_NOUN', 'package_NOUN', 'bottle_NOUN', 'lid_NOUN', 'seal_NOUN', 'wrap_NOUN', 'pump_NOUN']
        price_keywords = ['expensive_ADJ', 'price_NOUN', 'cheap_ADJ', 'cost_NOUN', 'priced_ADJ']
        mix_keywords = ['mix_NOUN', 'stir_VERB', 'mixes_VERB', 'dissolve_VERB', 'bead_VERB']
        words = [word.split('_')[0] for word in text.split()]
        if any(word in words for word in [k.split('_')[0] for k in taste_keywords]): categories.append('Taste/Flavor')
        if any(word in words for word in [k.split('_')[0] for k in packaging_keywords]): categories.append('Packaging')
        if any(word in words for word in [k.split('_')[0] for k in price_keywords]): categories.append('Price')
        if any(word in words for word in [k.split('_')[0] for k in mix_keywords]): categories.append('Mixing')
    return categories
negative_feedback['complaint_categories'] = negative_feedback['processed_text'].apply(categorize_product_complaint)
complaint_counts = Counter()
for categories_list in negative_feedback['complaint_categories']:
    for category in categories_list: complaint_counts[category] += 1
complaint_counts_df = pd.Series(complaint_counts).reset_index()
complaint_counts_df.columns = ['Category', 'Count']

# --- SCALING FOR LOGISTIC REGRESSION MODELS ---
numerical_cols_single_lr = ['nps', 'n_yrs']
scaler_single_lr = StandardScaler()
master_df[numerical_cols_single_lr] = scaler_single_lr.fit_transform(master_df[numerical_cols_single_lr])

# Single-Instance Predictor Model (5 Features)
sig_vars = ['loyalty', 'nps', 'n_yrs', 'email', 'sms']
X_single = master_df[sig_vars]
y_single = master_df['response']
single_instance_lr_model = LogisticRegression(random_state=42, max_iter=5000).fit(X_single, y_single)

# Overall Model Evaluation (4 Models)
ml_feature_cols = ['loyalty', 'nps', 'n_yrs', 'email', 'sms', 'call', 'brand_B1_contribution_2022', 'n_comp', 'portal', 'total_sales_2021', 'total_sales_2022', 'brand_B1_sales_2022', 'buying_frequency_2022', 'brand_engagement_2022', 'buying_frequency_B1_2022']
proc_df = master_df.copy()
for col in ['active_last_quarter', 'active_last_quarter_B1']: proc_df[col] = proc_df[col].apply(lambda x: 1 if x == 'Yes' else 0)
proc_df = pd.get_dummies(proc_df, columns=['Region'])

numerical_ml_cols = ['n_comp', 'nps', 'n_yrs', 'total_sales_2021', 'total_sales_2022', 'brand_B1_sales_2022', 'buying_frequency_2022', 'brand_engagement_2022', 'buying_frequency_B1_2022', 'brand_B1_contribution_2022']

final_ml_features = ml_feature_cols + [c for c in proc_df.columns if 'Region_' in c] + ['active_last_quarter', 'active_last_quarter_B1']

X_train_raw, X_test_raw, y_train, y_test = train_test_split(proc_df[final_ml_features], proc_df['response'], test_size=0.2, random_state=42)

scaler_ml = StandardScaler()
X_train_scaled = X_train_raw.copy()
X_test_scaled = X_test_raw.copy()

X_train_scaled[numerical_ml_cols] = scaler_ml.fit_transform(X_train_scaled[numerical_ml_cols])
X_test_scaled[numerical_ml_cols] = scaler_ml.transform(X_test_scaled[numerical_ml_cols])

models = {
    "Logistic Regression": LogisticRegression(max_iter=5000, random_state=42),
    "Naïve Bayes": GaussianNB(),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42)
}
th = {"Logistic Regression": 0.3947, "Naïve Bayes": 0.3232, "Decision Tree": 0.3375, "Random Forest": 0.3915}
roc_data = {}; confusion_matrix_data = {}; classification_report_data = {}; sensitivity_specificity_data = {}

for name, model in models.items():
    if name == "Logistic Regression":
        model.fit(X_train_scaled, y_train)
        probs = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train_raw, y_train)
        probs = model.predict_proba(X_test_raw)[:, 1]

    fpr, tpr, _ = roc_curve(y_test, probs)
    thresh = th[name]
    preds = (probs >= thresh).astype(int)

    roc_data[name] = {"fpr": fpr, "tpr": tpr, "auc": auc(fpr, tpr)}
    confusion_matrix_data[name] = confusion_matrix(y_test, preds).tolist()
    classification_report_data[name] = classification_report(y_test, preds, output_dict=True)

    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
    sensitivity_specificity_data[name] = {"sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp), "threshold": thresh}

# XAI Model & Explainers (7 Features)
xai_feature_list = ['loyalty', 'nps', 'n_yrs', 'email', 'sms', 'call', 'brand_B1_contribution_2022']
numerical_xai_cols = ['nps', 'n_yrs', 'brand_B1_contribution_2022']

X_xai_raw = master_df[xai_feature_list].copy()

scaler_xai_lr = StandardScaler()
X_xai_scaled = X_xai_raw.copy()
X_xai_scaled[numerical_xai_cols] = scaler_xai_lr.fit_transform(X_xai_scaled[numerical_xai_cols])

y_xai = master_df['response']
xai_lr_model = LogisticRegression(max_iter=5000, random_state=42).fit(X_xai_scaled, y_xai)

explainer_shap_lr = shap.Explainer(xai_lr_model.predict, X_xai_scaled)
explainer_lime_lr = lime.lime_tabular.LimeTabularExplainer(
    training_data=X_xai_scaled.values,
    feature_names=X_xai_scaled.columns.tolist(),
    class_names=['No Response', 'Response'],
    mode='classification'
)

# Pre-calculate Global Visual Artifacts (Base64)
# SHAP Global Importance
plt.figure(figsize=(10, 6))
shap_values_global = explainer_shap_lr(X_xai_scaled.sample(min(200, len(X_xai_scaled)), random_state=42))
shap.summary_plot(shap_values_global, X_xai_scaled.sample(min(200, len(X_xai_scaled)), random_state=42), plot_type="bar", show=False)
buf_shap = BytesIO(); plt.savefig(buf_shap, format="PNG", bbox_inches='tight'); plt.close(); global_shap_b64 = base64.b64encode(buf_shap.getvalue()).decode('utf-8')

# Word Cloud
stop_words = set(stopwords.words('english')).union(['coffee', 'taste', 'chocolate', 'flavor', 'common', 'not', 'milk'])
feedback_all = " ".join(data_sentiment['processed_text'].dropna().apply(lambda x: " ".join([t.split('_')[0] for t in x.split() if '_' in t])))
wc = WordCloud(background_color='white', width=1000, height=500, colormap='Set2', prefer_horizontal=0.9).generate(feedback_all)
buf_wc = BytesIO(); plt.imshow(wc, interpolation='bilinear'); plt.axis('off'); plt.savefig(buf_wc, format="PNG", bbox_inches='tight'); plt.close(); wordcloud_b64 = base64.b64encode(buf_wc.getvalue()).decode('utf-8')

# Global KPIs
total_partners = master_df.shape[0]
total_responders = master_df['response'].sum()
overall_response_rate = master_df['response'].mean()
avg_sales_2021 = master_df['total_sales_2021'].mean()
avg_sales_2022 = master_df['total_sales_2022'].mean()
avg_b1_sales_2022 = master_df['brand_B1_sales_2022'].mean()

# EDA Figures
# Monthly Trend
transaction_data['date'] = pd.to_datetime(transaction_data['Year'].astype(str) + '-' + transaction_data['Month'].astype(str), format='%Y-%m')
transaction_data_merged = transaction_data.merge(master_df[['ChannelPartnerID', 'response']], on='ChannelPartnerID', how='left')
unique_partner_responses = transaction_data_merged.groupby(['Year', 'Month', 'ChannelPartnerID'])['response'].first().reset_index()
monthly_response_rate_df = unique_partner_responses.groupby(['Year', 'Month'])['response'].mean().reset_index().rename(columns={'response': 'monthly_response_rate'})
monthly_trend_df = monthly_response_rate_df.copy()
monthly_trend_df['Year_str'] = monthly_trend_df['Year'].astype(str)
fig_monthly_response_trend = px.line(monthly_trend_df, x="Month", y="monthly_response_rate", color="Year_str",
                                     title="Monthly Response Rate Trend", markers=True, color_discrete_sequence=[COLORS[0], COLORS[1]])
fig_monthly_response_trend.update_layout(
    margin=STD_MARGIN, font=dict(size=10), plot_bgcolor='white', paper_bgcolor='white',
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=8)),
    title_font=dict(size=12)
)

# Top Partners
top_partners = (transaction_data.groupby("ChannelPartnerID").agg(Sales=("Sales", "sum")).reset_index().sort_values("Sales", ascending=False).head(5))
fig_top_partners = go.Figure(go.Bar(
    y=top_partners['ChannelPartnerID'].astype(str), x=top_partners['Sales'],
    orientation='h', text=[f"${x/1000:.0f}K" for x in top_partners['Sales']],
    textposition='inside', marker=dict(color=COLORS[1]),
    hovertemplate="<b>Partner: %{y}</b><br>Sales: $%{x:,.0f}<extra></extra>"
))
fig_top_partners.update_layout(
    title="Top Selling Partners", margin=STD_MARGIN, font=dict(size=10),
    paper_bgcolor='white', plot_bgcolor='white', title_font=dict(size=12),
    xaxis=dict(showgrid=True, gridcolor='#eee', tickfont=dict(size=8)),
    yaxis=dict(autorange='reversed', showgrid=False, tickfont=dict(size=8))
)

# Brandwise Achievement
brand_achievement_2022 = transaction_data[transaction_data['Year'] == 2022].groupby('Brand')['Sales'].sum().reset_index()
brand_achievement_2022 = brand_achievement_2022.rename(columns={'Sales': 'achieved'})
brand_achievement_2022['brand_label'] = brand_achievement_2022['Brand'].map(BRAND_ICONS)
fig_brand_achievement = go.Figure()

fig_brand_achievement.add_bar(
    y=brand_achievement_2022['brand_label'],
    x=brand_achievement_2022['achieved'],
    orientation='h',
    marker=dict(color=COLORS[0]),
    width=0.7,
    showlegend=False,
    customdata=brand_achievement_2022['Brand'],
    text=[f"${a/1e6:.1f}M" for a in brand_achievement_2022['achieved']],
    textposition='inside'
)

fig_brand_achievement.update_layout(
    title="Brand Achievement (Click for Top Partners)",
    margin=STD_MARGIN,
    plot_bgcolor='white',
    paper_bgcolor='white',
    height=280,
    xaxis=dict(showgrid=False, showticklabels=False),
    yaxis=dict(autorange='reversed', title_font=dict(size=10), tickfont=dict(size=10))
)
# Top 15 Comparison
top_15_b1_responders = master_df[master_df['response'] == 1].sort_values(by='brand_B1_contribution_2022', ascending=False).head(15)
top_15_fig = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=("By Region", "By Activity"))
top_15_fig.add_trace(go.Bar(x=top_15_b1_responders['ChannelPartnerID'].astype(str), y=top_15_b1_responders['brand_B1_contribution_2022'],
                            marker_color=[COLORS[i % len(COLORS)] for i in range(15)], showlegend=False, hovertemplate='ChannelPartnerID: %{x}<br>Contribution: %{y:.2f}'), row=1, col=1)
top_15_fig.add_trace(go.Bar(x=top_15_b1_responders['ChannelPartnerID'].astype(str), y=top_15_b1_responders['brand_B1_contribution_2022'],
                            marker_color=top_15_b1_responders['active_last_quarter_B1'].map({'Yes': COLORS[0], 'No': COLORS[1]}), showlegend=False, hovertemplate='ChannelPartnerID: %{x}<br>Contribution: %{y:.2f}<br>Active Last Quarter B1: %{marker.color}'), row=2, col=1)
top_15_fig.update_layout(
    title="Top 15 B1 Contributors",
    margin=STD_MARGIN,
    paper_bgcolor='white',
    plot_bgcolor='white',
    height=280
)

top_15_fig.update_xaxes(title="Channel Partner ID", showticklabels=False, tickangle=45, tickfont=dict(size=8))
top_15_fig.update_yaxes(title="B1 Contribution", title_font=dict(size=10), tickfont=dict(size=10))
top_15_fig.update_annotations(font_size=10)


# --- 3. HELPER FUNCTIONS ---
def create_response_rate_bar_chart(data, group_var):

    total_responders = data[data["response"] == 1].shape[0]

    table = data.groupby(group_var)["response"].agg(["count", "sum"])
    table.columns = ["N", "N+"]
    table["RR"] = (table["N+"] / total_responders) * 100
    table = table.reset_index()

    fig = px.bar(
        table,
        x=group_var,
        y="RR",
        color_discrete_sequence=[COLORS[0]],
        labels={
            group_var: group_var.replace("_"," ").title(),
            "RR": "Response Rate (%)"
        }
    )

    fig.update_layout(
        height=260,
        margin=STD_MARGIN,
        plot_bgcolor='white',
        paper_bgcolor='white',
        xaxis_title=group_var.replace("_"," ").title(),
        yaxis_title="Response Rate (%)",
        font=dict(size=10)
    )
    fig.update_xaxes(tickangle=45, tickfont=dict(size=8))

    return fig

def create_cm_heatmap(cm, model_name):
    z = cm; x = ['Predicted: 0', 'Predicted: 1']; y = ['Actual: 0', 'Actual: 1']
    annotations = [dict(x=x[j], y=y[i], text=str(val), showarrow=False, font=dict(color='white' if val > (np.max(z)/2) else 'black', size=10)) for i, row in enumerate(z) for j, val in enumerate(row)]
    fig = go.Figure(data=go.Heatmap(z=z, x=x, y=y, colorscale='Blues', showscale=False))
    fig.update_layout(title=dict(text=f"CM: {model_name}", font=dict(size=10)), annotations=annotations, margin=dict(l=30, r=10, t=30, b=30), height=180, paper_bgcolor='white', plot_bgcolor='white', xaxis=dict(side='bottom', tickfont=dict(size=9)), yaxis=dict(autorange='reversed', tickfont=dict(size=9)))
    return fig

def generate_wordcloud_b64(data_df, extra_stopwords_list=None):
    stops = set(stopwords.words('english')).union(['coffee', 'taste', 'chocolate', 'flavor', 'common', 'not', 'milk'])
    if extra_stopwords_list: stops.update([s.strip().lower() for s in extra_stopwords_list])
    all_tokens = []
    if 'processed_text' in data_df.columns:
        for text_item in data_df['processed_text'].dropna():
            tokens = [token.split('_')[0] for token in text_item.split() if '_' in token]
            filtered = [t for t in tokens if t.lower() not in stops]
            all_tokens.extend(filtered)
    text_data = " ".join(all_tokens)
    if not text_data.strip(): return ""
    wc = WordCloud(background_color='white', width=1000, height=500, colormap='Set2', prefer_horizontal=0.9).generate(text_data)
    buf_wc = BytesIO(); plt.imshow(wc, interpolation='bilinear'); plt.axis('off'); plt.savefig(buf_wc, format="PNG", bbox_inches='tight'); plt.close(); return base64.b64encode(buf_wc.getvalue()).decode('utf-8')

def create_sentiment_donut(sentiment_df):
    color_map = {'Positive': '#2ecc71', 'Neutral': '#f1c40f', 'Negative': '#e74c3c'}
    colors = [color_map.get(label, '#333') for label in sentiment_df['sentiment_label']]
    fig = go.Figure(data=[go.Pie(labels=sentiment_df['sentiment_label'], values=sentiment_df['count'], hole=0.3, marker=dict(colors=colors), textinfo='percent+label', hoverinfo='label+percent+value',
                                 domain={'x': [0, 1], 'y': [0, 1]})])
    fig.update_layout(annotations=[dict(text='Sentiment<br>breakdown', x=0.5, y=0.5, font_size=10, showarrow=False)],
                      margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor='white', showlegend=False,
                      height=200)
    return fig

def create_overall_sentiment_gauge(avg_score):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=avg_score,
        domain={'x': [0, 1], 'y': [0, 1]},
        title = {'text': "<b>Overall Sentiment Score</b><br><span style='font-size:0.8em;color:gray'>(1=Negative, 5=Positive)</span>"},
        gauge={
            'axis': {'range': [1, 5], 'tickwidth': 1, 'tickcolor': "#333"},
            'bar': {'color': PRIMARY_BLUE},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "#dee2e6",
            'steps': [
                {'range': [1, 2.5], 'color': '#e74c3c', 'name': 'Negative'},
                {'range': [2.5, 3.5], 'color': '#f1c40f', 'name': 'Neutral'},
                {'range': [3.5, 5], 'color': '#2ecc71', 'name': 'Positive'}
            ],
            'threshold' : {'line': {'color': "red", 'width': 4}, 'thickness': 0.75, 'value': avg_score}
        }
    ))
    fig.update_layout(
        margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor='white',
        font={'color': "#333", 'family': "Arial"}
    )
    return fig


# --- 4. TAB RENDERING FUNCTIONS ---

def render_eda_tab():
    return html.Div(style=DASH_STYLE["tab_panel"], children=[
        html.Div(style=DASH_STYLE["row_20"], children=[
            html.Div(style={**DASH_STYLE["kpi_card"], "backgroundColor": PRIMARY_BLUE}, children=[html.Div("Total Partners", style={"fontSize": "0.75em"}), html.Div(f"{total_partners:,}", style={"fontSize": "1.3em", "fontWeight": "bold"})]),
            html.Div(style={**DASH_STYLE["kpi_card"], "backgroundColor": ACCENT_ORANGE}, children=[html.Div("Total Responders", style={"fontSize": "0.75em"}), html.Div(f"{total_responders:,}", style={"fontSize": "1.3em", "fontWeight": "bold"})]),
            html.Div(style={**DASH_STYLE["kpi_card"], "backgroundColor": COLORS[2]}, children=[html.Div("Response Rate", style={"fontSize": "0.75em"}), html.Div(f"{overall_response_rate:.2%}", style={"fontSize": "1.3em", "fontWeight": "bold"})]),
            html.Div(style={**DASH_STYLE["kpi_card"], "backgroundColor": COLORS[3]}, children=[html.Div("Avg Sales 2021", style={"fontSize": "0.75em"}), html.Div(f"${avg_sales_2021/1000:.1f}K", style={"fontSize": "1.3em", "fontWeight": "bold"})]),
            html.Div(style={**DASH_STYLE["kpi_card"], "backgroundColor": COLORS[4]}, children=[html.Div("Avg Sales 2022", style={"fontSize": "0.75em"}), html.Div(f"${avg_sales_2022/1000:.1f}K", style={"fontSize": "1.3em", "fontWeight": "bold"})]),
            html.Div(style={**DASH_STYLE["kpi_card"], "backgroundColor": COLORS[5]}, children=[html.Div("Avg B1 Sales 2022", style={"fontSize": "0.75em"}), html.Div(f"${avg_b1_sales_2022/1000:.1f}K", style={"fontSize": "1.3em", "fontWeight": "bold"})])
        ]),
        html.Div(style=DASH_STYLE["row_40"], children=[
            html.Div(style=DASH_STYLE["chart_card"], children=[dcc.Dropdown(id="eda-dropdown", options=[{"label": c.replace("_"," ").title(), "value": c} for c in ["nps", "n_comp", "n_yrs", "total_sales_2021", "total_sales_2022"]], value="nps", clearable=False, style={"fontSize": "0.8em"}), dcc.Graph(id="eda-graph", style={"flexGrow": 1}, config={"displayModeBar": False}), html.Div(id="eda-inference-box", style={"fontSize": "0.7em", "color": "#555", "padding": "4px", "backgroundColor": "#f0f0f0", "borderRadius": "4px"})]),
            html.Div(style=DASH_STYLE["chart_card"], children=[dcc.Dropdown(id="rr-dropdown", options=[{"label": c.replace("_"," ").title(), "value": c} for c in categorical_vars_for_rr], value="loyalty", clearable=False, style={"fontSize": "0.8em"}), dcc.Graph(id="rr-bar-chart", style={"flexGrow": 1}, config={"displayModeBar": False})]),
            html.Div(style=DASH_STYLE["chart_card"], children=[dcc.Graph(figure=fig_monthly_response_trend, style={"height": "100%"}, config={"displayModeBar": False})])
        ]),
        html.Div(style=DASH_STYLE["row_40"], children=[
            html.Div(style=DASH_STYLE["chart_card"], children=[
                dcc.Graph(
                    id="brand-achievement-graph",
                    figure=fig_brand_achievement,
                    style={"height": "100%"},
                    config={"displayModeBar": False}
                ),
                html.Div(id="brand-drilldown-box", style={"flexGrow": 1, "overflowY": "auto", "fontSize": "0.75em", "borderTop": "1px solid #eee", "padding": "5px"})
            ]),
            html.Div(style=DASH_STYLE["chart_card"], children=[dcc.Graph(figure=fig_top_partners, style={"height": "100%"}, config={"displayModeBar": False})]),
            html.Div(style=DASH_STYLE["chart_card"], children=[dcc.Graph(figure=top_15_fig, style={"height": "100%"}, config={"displayModeBar": False})])
        ])
    ])

def render_model_tab():
    df_auc_comp = pd.DataFrame([{"Model": k, "AUC": v["auc"]} for k,v in roc_data.items()]).sort_values("AUC", ascending=False)
    best_model_name = df_auc_comp.iloc[0]['Model'] if not df_auc_comp.empty else 'N/A'
    best_model_auc = df_auc_comp.iloc[0]['AUC'] if not df_auc_comp.empty else 'N/A'

    return html.Div(style=DASH_STYLE["tab_panel"], children=[
        html.Div(style=DASH_STYLE["row_35"], children=[html.Div(style={**DASH_STYLE["chart_card"], "padding": "10px"}, children=[html.H6("Response Predictor (LR)", style={"color": PRIMARY_BLUE, "margin": "0"}), html.Div(style={"display": "flex", "gap": "10px", "flexGrow": 1}, children=[html.Div(style={"flex": 1}, children=[html.Label("Loyalty", style={"fontSize": "0.8em"}), dcc.Input(id="input-loyalty", type="number", value=1, min=0, max=1, style={"width": "100%"})]), html.Div(style={"flex": 1}, children=[html.Label("NPS", style={"fontSize": "0.8em"}), dcc.Input(id="input-nps", type="number", value=7, min=0, max=10, style={"width": "100%"})]), html.Div(style={"flex": 1}, children=[html.Label("Years", style={"fontSize": "0.8em"}), dcc.Input(id="input-n-yrs", type="number", value=5, style={"width": "100%"})]), html.Div(style={"flex": 1}, children=[html.Label("Email", style={"fontSize": "0.8em"}), dcc.Input(id="input-email", type="number", value=1, min=0, max=1, style={"width": "100%"})]), html.Div(style={"flex": 1}, children=[html.Label("SMS", style={"fontSize": "0.8em"}), dcc.Input(id="input-sms", type="number", value=1, min=0, max=1, style={"width": "100%"})]), html.Div(style={**DASH_STYLE["chart_card"], "flex": 1.5, "backgroundColor": "#e9ecef", "border": f"2px solid {ACCENT_ORANGE}", "textAlign": "center", "justifyContent": "center"}, children=[html.Div("Predicted Response", style={"fontWeight": "bold", "fontSize": "0.8em"}), html.Div(id="prediction-result-display", style={"fontSize": "1.6em", "fontWeight": "bold", "color": PRIMARY_BLUE})])])])]),
        html.Div(style=DASH_STYLE["row_45"], children=[html.Div(style={**DASH_STYLE["chart_card"], "flex": 1.5}, children=[dcc.Dropdown(id="model-selector-dropdown", options=[{"label": n, "value": n} for n in models.keys()], value="Decision Tree", clearable=False), dcc.Graph(id="evaluation-roc-graph", style={"flexGrow": 1}, config={"displayModeBar": False})]), html.Div(style=DASH_STYLE["chart_card"], children=[dcc.Graph(id="evaluation-cm-heatmap", style={"height": "50%"}, config={"displayModeBar": False}), html.Div(id="evaluation-report-text", style={"height": "50%", "overflowY": "auto", "backgroundColor": "#f8f9fa", "padding": "5px", "fontSize": "0.7em", "fontFamily": "monospace"})])]),
        html.Div(style=DASH_STYLE["row_20"], children=[html.Div(style={**DASH_STYLE["chart_card"], "flex": 1}, children=[html.Div(style={"display": "flex", "justifyContent": "space-around", "alignItems": "center", "height": "100%"}, children=[html.Div([html.Div("Sensitivity", style={"fontSize": "0.75em"}), html.Div(id="summary-sensitivity", style={"fontWeight": "bold", "fontSize": "1.2em"})]), html.Div([html.Div("Specificity", style={"fontSize": "0.75em"}), html.Div(id="summary-specificity", style={"fontWeight": "bold", "fontSize": "1.2em"})]), html.Div([html.Div("Opt. Threshold", style={"fontSize": "0.75em"}), html.Div(id="summary-threshold", style={"fontWeight": "bold", "fontSize": "1.2em", "color": ACCENT_ORANGE})])])]), html.Div(style={**DASH_STYLE["chart_card"], "flex": 1.5}, children=[dash_table.DataTable(data=df_auc_comp.to_dict("records"), columns=[{"name": i, "id": i} for i in df_auc_comp.columns], style_table={"height": "80px"}, style_cell={"textAlign": "left", "fontSize": "0.8em", "padding": "4px"}, style_header={"backgroundColor": PRIMARY_BLUE, "color": "white", "fontWeight": "bold"}), html.Div(f"Best Model: {best_model_name} ({best_model_auc:.2f} AUC)", style={"fontWeight": "bold", "color": "#28a745", "fontSize": "0.85em", "marginTop": "2px"})])])
    ])

def render_interpret_tab():
    return html.Div(style=DASH_STYLE["tab_panel"], children=[
        html.Div(style=DASH_STYLE["row_40"], children=[
            html.Div(style={**DASH_STYLE["chart_card"], "flex": "0 0 25%", "padding": "10px"}, children=[html.H6("Channel Partner ID", style={"margin": "0 0 5px 0", "fontSize": "0.9em", "color": PRIMARY_BLUE}), dcc.Dropdown(id="interpret-partner-dropdown", options=[{'label': str(pid), 'value': str(pid)} for pid in master_df['ChannelPartnerID'].unique()], value=str(master_df['ChannelPartnerID'].iloc[0]) if not master_df.empty else None, clearable=False, searchable=True, style={"fontSize": "0.85em"}), html.Div(id="partner-prediction-info", style={
                "marginTop": "15px", "fontSize": "0.85em", "padding": "10px", "backgroundColor": "#f8f9fa", "borderRadius": "5px", "border": "1px solid #dee2e6", "flexGrow": 1}, children=[])]),
            html.Div(style={**DASH_STYLE["chart_card"], "flex": "0 0 75%", "justifyContent": "center"}, children=[html.H6("Individual Feature Contribution (SHAP Waterfall)", style={
                "margin": "0 0 5px 0", "textAlign": "center", "fontSize": "0.9em"}), html.Div(id="shap-waterfall-container", style={
                "height": "100%", "width": "100%"})])
        ]),
        html.Div(style=DASH_STYLE["row_60"], children=[
            html.Div(style=DASH_STYLE["chart_card"], children=[html.H6("Global Feature Importance (SHAP)", style={
                "margin": "0 0 5px 0", "textAlign": "center", "fontSize": "0.9em"}), html.Img(
                src=f'data:image/png;base64,{global_shap_b64}', style={'width': '100%', 'height': '100%', 'objectFit': 'contain'})]),
            html.Div(style={**DASH_STYLE["chart_card"]}, children=[html.H6("Local Surrogate Explanation (LIME)", style={
                "margin": "0 0 5px 0", "textAlign": "center", "fontSize": "0.9em"}), html.Div(id="lime-explanation-container", style={
                "height": "100%", "width": "100%"})])
        ])
    ])

def render_sentiment_tab():
    total_f = sentiment_counts_df['count'].sum()
    pct = {row['sentiment_label']: round((row['count'] / total_f) * 100) for _, row in sentiment_counts_df.iterrows()}
    avg_compound = data_sentiment['compound_sentiment'].mean()
    scaled_score = ((avg_compound + 1) * 2) + 1
    fig_gauge = create_overall_sentiment_gauge(scaled_score)
    fig_donut = create_sentiment_donut(sentiment_counts_df)

    fig_hist = px.histogram(
        data_sentiment, x='compound_sentiment', color='sentiment_label',
        color_discrete_map={'Positive': '#2ecc71', 'Neutral': '#f1c40f', 'Negative': '#e74c3c'},
        nbins=20, title='Score Distribution'
    ).update_layout(margin=STD_MARGIN, plot_bgcolor='white', paper_bgcolor='white')

    fig_complaints = px.bar(
        complaint_counts_df, x='Category', y='Count', title='Top 4 Complaints',
        color_discrete_sequence=[ACCENT_ORANGE]
    ).update_layout(height=180, margin=STD_MARGIN, plot_bgcolor='white', paper_bgcolor='white')

    return html.Div(style=DASH_STYLE["tab_panel"], children=[
        html.Div(style={"height": "25%", "display": "flex", "gap": "6px"}, children=[
            html.Div(style={**DASH_STYLE["chart_card"], "flex": 1}, children=[
                html.H6("Overall Sentiment Level", style={"margin": "0", "fontSize": "0.85em", "textAlign": "center"}),
                dcc.Graph(figure=fig_gauge, style={"height": "100%"}, config={'displayModeBar': False})
            ]),
            html.Div(style={**DASH_STYLE["chart_card"], "flex": 1}, children=[
                html.Div(style={"display": "flex", "alignItems": "center", "height": "100%", "padding": "5px 0"}, children=[
                    html.Div(style={"flex": "0 0 65%", "height": "100%"}, children=[
                        dcc.Graph(figure=fig_donut, style={"height": "100%"}, config={'displayModeBar': False})
                    ]),
                    html.Div(style={
                        "flex": "0 0 35%",
                        "fontSize": "0.8em",
                        "display": "flex",
                        "flexDirection": "column",
                        "justifyContent": "center",
                        "gap": "4px",
                        "paddingLeft": "5px"
                    }, children=[
                        html.Div([html.Span("👍 ", style={"color": "#2ecc71"}), html.B(f"{pct.get('Positive', 0)}%"), " Positive"]),
                        html.Div([html.Span("👎 ", style={"color": "#e74c3c"}), html.B(f"{pct.get('Negative', 0)}%"), " Negative"]),
                        html.Div([html.Span("😐 ", style={"color": "#f1c40f"}), html.B(f"{pct.get('Neutral', 0)}%"), " Neutral"])
                    ])
                ])
            ])
        ]),
        html.Div(style={"height": "40%", "display": "flex", "gap": "6px"}, children=[
            html.Div(style=DASH_STYLE["chart_card"], children=[dcc.Graph(figure=fig_hist, style={"height": "100%"}, config={"displayModeBar": False})]),
            html.Div(style=DASH_STYLE["chart_card"], children=[
                html.H6("Feedback Word Cloud", style={"margin": "0", "textAlign": "center", "fontSize": "0.85em"}),
                html.Div(style={"padding": "5px", "display": "flex", "gap": "5px", "alignItems": "center"}, children=[
                    html.Label("Add Stopwords:", style={"fontSize": "0.8em"}),
                    dcc.Input(id="stopword-input", type="text", placeholder="comma separated (e.g., brand, product)", style={"flexGrow": 1, "fontSize": "0.8em"})
                ]),
                html.Div(id="wordcloud-container", style={"flexGrow": 1, "overflow": "hidden", "display": "flex", "justifyContent": "center"}, children=[
                    html.Img(src=f'data:image/png;base64,{wordcloud_b64}', style={'width': '100%', 'height': '100%', 'objectFit': 'contain'}) if wordcloud_b64 else html.Div("Generating word cloud...")
                ])
            ])
        ]),
        html.Div(style={"height": "35%", "display": "flex", "gap": "6px"}, children=[
            html.Div(style=DASH_STYLE["chart_card"], children=[
                html.Div(style={"display": "flex", "justifyContent": "space-between", "alignItems": "center", "marginBottom": "5px"}, children=[
                    html.H6("Top Feedback", style={"margin": "0", "fontSize": "0.85em"}),
                    dcc.Dropdown(id="sentiment-feedback-dropdown",
                                 options=[{'label': k, 'value': k} for k in ['Positive', 'Negative', 'Neutral']],
                                 value='Positive', clearable=False, style={"width": "120px", "fontSize": "0.8em"})
                ]),
                html.Div(id="top-feedback-table-container", style={"flexGrow": 1, "overflowY": "auto"})
            ]),
            html.Div(style=DASH_STYLE["chart_card"], children=[dcc.Graph(figure=fig_complaints, style={"height": "100%"}, config={'displayModeBar': False})])
        ])
    ])


# --- 5. DASH APP INITIALIZATION ---
app = dash.Dash(__name__, suppress_callback_exceptions=True)
server = app.server # This is important for Render to find the Flask server
app.layout = html.Div(style=DASH_STYLE["main_container"], children=[
    html.Div(style={
        "backgroundColor": "white", "padding": "5px 20px", "borderBottom": "1px solid #dee2e6", "display": "flex", "justifyContent": "space-between", "alignItems": "center", "height": "6vh", "boxSizing": "border-box"}, children=[
        html.H2([html.Span("FMCG", style={"color": PRIMARY_BLUE, "fontWeight": "bold"}), html.Span(" Dashboard", style={"color": ACCENT_ORANGE})], style={
            "margin": "0", "fontSize": "1.4em"}),
        dcc.Tabs(id="main-tabs-selector", value="tab-eda", children=[dcc.Tab(label="EDA", value="tab-eda"), dcc.Tab(label="Model", value="tab-model"), dcc.Tab(label="Explainable AI", value="tab-interpret"), dcc.Tab(label="Sentiment", value="tab-sentiment")], style={
            "height": "40px"})
    ]),
    html.Div(id="main-tab-content", style=DASH_STYLE["tab_panel"])
])

# --- 6. CALLBACKS ---
# Main Tab Switching Callback
@app.callback(Output("main-tab-content", "children"), [Input("main-tabs-selector", "value")])
def update_tab(tab):
    if tab == "tab-eda": return render_eda_tab()
    elif tab == "tab-model": return render_model_tab()
    elif tab == "tab-interpret": return render_interpret_tab()
    elif tab == "tab-sentiment": return render_sentiment_tab()
    return "Tab not found."

# EDA Callbacks
@app.callback([Output("eda-graph", "figure"), Output("eda-inference-box", "children")], [Input("eda-dropdown", "value")])
def up_eda(col):
    fig = px.box(master_df, x="response", y=col, color="response", color_discrete_sequence=COLORS).update_layout(margin=dict(l=10, r=10, t=20, b=10), font=dict(size=9))
    inference_map = {
    "nps": "Responders have a higher median NPS score, suggesting Net Promoter Score has a positive effect on campaign reaction.",
    "n_comp": "Responders tend to have a lower median number of complaints, indicating customer satisfaction correlates with response.",
    "n_yrs": "Higher median tenure (n_yrs) is observed among responders, showing longer engagement drives better response rates.",
    "total_sales_2021": "High-sales partners in 2021 were more likely to respond, reinforcing that established high-performers are more engaged.",
    "total_sales_2022": "Similar to 2021, 2022 sales distribution shows that more active, high-revenue partners exhibit higher campaign receptivity."}
    return fig, inference_map.get(col, "Analysis of feature distribution across responders.")

@app.callback(Output("rr-bar-chart", "figure"), [Input("rr-dropdown", "value")])
def up_rr(var): return create_response_rate_bar_chart(master_df, var)

@app.callback(Output("brand-drilldown-box", "children"), [Input("brand-achievement-graph", "clickData")])
def update_brand_drilldown_box(clickData):
    if not clickData: return html.Div("Click a brand bar to see top 5 contributors.", style={"fontSize": "0.8em", "padding": "5px"})

    selected_brand = clickData['points'][0]['customdata']

    df = transaction_data[transaction_data["Brand"] == selected_brand].groupby("ChannelPartnerID")["Sales"].sum().nlargest(5).reset_index()

    return html.Div([
        html.Div(f"Top 5 Partners for Brand {selected_brand} ({BRAND_ICONS.get(selected_brand, '')}):", style={"fontSize": "0.8em", "fontWeight": "bold", "marginBottom": "5px"}),
        html.Table([
            html.Thead(html.Tr([html.Th("Partner ID", style={"fontSize": "0.7em"}), html.Th("Sales", style={"fontSize": "0.7em"})])),
            html.Tbody([html.Tr([html.Td(str(row["ChannelPartnerID"]), style={"fontSize": "0.7em"}), html.Td(f"${row["Sales"]:,.0f}", style={"fontSize": "0.7em"})]) for index, row in df.iterrows()])
        ], style={'width': '100%', 'borderCollapse': 'collapse', 'textAlign': 'left'})
    ])

# Predictive Model Callbacks
@app.callback(Output("prediction-result-display", "children"), [Input("input-loyalty", "value"), Input("input-nps", "value"), Input("input-n-yrs", "value"), Input("input-email", "value"), Input("input-sms", "value")])
def pred_inst(l, n, y, e, s):
    input_data = pd.DataFrame([{'loyalty': l, 'nps': n, 'n_yrs': y, 'email': e, 'sms': s}])
    input_data[numerical_cols_single_lr] = scaler_single_lr.transform(input_data[numerical_cols_single_lr])

    p = single_instance_lr_model.predict_proba(input_data)[0][1]
    return f"{('Yes' if p >= 0.5 else 'No')} ({p:.1%})"

@app.callback([Output("evaluation-roc-graph", "figure"), Output("evaluation-cm-heatmap", "figure"), Output("evaluation-report-text", "children"), Output("summary-sensitivity", "children"), Output("summary-specificity", "children"), Output("summary-threshold", "children")], [Input("model-selector-dropdown", "value")])
def up_model(sm):
    roc = roc_data[sm]; cm = confusion_matrix_data[sm]; report = classification_report_data[sm]; summ = sensitivity_specificity_data[sm]
    fig_roc = go.Figure(data=go.Scatter(x=roc['fpr'], y=roc['tpr'], mode='lines', name=f"ROC curve (area = {roc['auc']:.2f})", line=dict(color=PRIMARY_BLUE)))
    fig_roc.add_shape(type='line', line=dict(dash='dash', color='#666'), x0=0, y0=0, x1=1, y1=1)
    fig_roc.update_layout(margin=dict(l=30, r=10, t=30, b=30), plot_bgcolor='white', font=dict(size=9))
    return fig_roc, create_cm_heatmap(cm, sm), html.Pre(pd.DataFrame(report).transpose().round(2).to_string()), f"{summ['sensitivity']:.4f}", f"{summ['specificity']:.4f}", f"{summ['threshold']:.4f}"

# Interpret Tab Callbacks
@app.callback([Output("shap-waterfall-container", "children"), Output("lime-explanation-container", "children"), Output("partner-prediction-info", "children")], [Input("interpret-partner-dropdown", "value")])
def update_local_interpretability(partner_id):
    if partner_id is None: return "", "", ""
    partner_row_raw = master_df[master_df['ChannelPartnerID'] == str(partner_id)]
    if partner_row_raw.empty: return "Partner ID not found.", "", ""

    partner_features_scaled = partner_row_raw[xai_feature_list].copy()
    partner_features_scaled[numerical_xai_cols] = scaler_xai_lr.transform(partner_features_scaled[numerical_xai_cols])

    plt.figure(figsize=(9, 4));
    shap_values_local = explainer_shap_lr(partner_features_scaled)
    shap.plots.waterfall(shap_values_local[0], show=False)
    plt.title(f"SHAP: Partner {partner_id}", fontsize=10)
    buf_shap = BytesIO(); plt.savefig(buf_shap, format="PNG", bbox_inches='tight'); plt.close(); shap_img = base64.b64encode(buf_shap.getvalue()).decode('utf-8')

    def predict_proba_lime(x):
        df_x = pd.DataFrame(x, columns=X_xai_scaled.columns)
        return xai_lr_model.predict_proba(df_x)

    plt.figure(figsize=(9, 4));
    exp = explainer_lime_lr.explain_instance(data_row=partner_features_scaled.values[0], predict_fn=predict_proba_lime, num_features=len(xai_feature_list))
    fig_lime = exp.as_pyplot_figure(); plt.title(f"LIME: Partner {partner_id}", fontsize=10)
    buf_lime = BytesIO(); plt.savefig(buf_lime, format="PNG", bbox_inches='tight'); plt.close(fig_lime); lime_img = base64.b64encode(buf_lime.getvalue()).decode('utf-8')

    prob_resp = xai_lr_model.predict_proba(partner_features_scaled)[0][1]
    actual_outcome = "Responded" if partner_row_raw.iloc[0]['response'] == 1 else "No Response"
    prob_color = "green" if prob_resp > 0.5 else ACCENT_ORANGE
    metadata = [html.P([html.B("Actual Outcome: "), actual_outcome]), html.P([html.B("Response Prob: "), f"{prob_resp:.2%}"], style={'color': prob_color, 'fontWeight': 'bold', 'marginTop': '5px'})]

    return html.Img(src=f'data:image/png;base64,{shap_img}', style={'width': '100%', 'height': '100%', 'objectFit': 'contain'}), \
           html.Img(src=f'data:image/png;base64,{lime_img}', style={'width': '100%', 'height': '100%', 'objectFit': 'contain'}), metadata

# Sentiment Callbacks
@app.callback(Output("wordcloud-container", "children"), [Input("stopword-input", "value")])
def up_wc(extra_stopwords):
    extra_stopwords_list = [s.strip().lower() for s in extra_stopwords.split(',')] if extra_stopwords else []
    b64 = generate_wordcloud_b64(data_sentiment, extra_stopwords_list)
    return html.Div(style={"flexGrow": 1, "overflow": "hidden", "display": "flex", "justifyContent": "center"}, children=[
        html.Img(src=f'data:image/png;base64,{b64}', style={'width': '100%', 'height': '100%', 'objectFit': 'contain'}) if b64 else html.Div("Generating word cloud...")
    ])

@app.callback(Output("top-feedback-table-container", "children"), [Input("sentiment-feedback-dropdown", "value")])
def up_sent_table(st):
    top_df = data_sentiment[data_sentiment['sentiment_label'] == st].sort_values('compound_sentiment', ascending=(st == 'Negative')).head(5)
    fig = go.Figure(data=[go.Table(header=dict(values=['Comment', 'Score'], fill_color=PRIMARY_BLUE, font=dict(color='white', size=11)), cells=dict(values=[top_df['text'].str.strip(), top_df['compound_sentiment'].round(3)], fill_color='lavender', align='left'))])
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=250)
    return dcc.Graph(figure=fig, config={'displayModeBar': False})

# --- 7. LAUNCH SERVER ---
if __name__ == '__main__':
    app.run_server(debug=True) # Set debug=False for production

