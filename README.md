# 📊 Customer Segmentation & Market Basket Analysis Web Application

## 🧠 Overview
This project is a **Data Science web application** built using **Streamlit** that analyzes
retail transaction data to extract actionable insights on customer behavior and purchasing
patterns.

The application applies proven data science techniques to solve real-world business problems:
- 👥 **Customer Segmentation** using K-Means clustering
- 🛒 **Market Basket Analysis** using the Apriori algorithm

It supports both **CSV dataset uploads** and a **built-in sample dataset**, making it easy to
explore the application without external data.

---

## 🎯 Why This Project
Retail organizations often collect large volumes of transactional data but struggle to
translate it into meaningful insights. This application demonstrates how data science can be
used to:
- Understand different customer purchasing behaviors
- Identify customer segments for targeted marketing
- Discover product associations for cross-selling and recommendations
- Enable data-driven decision-making

---

## 🚀 Key Features

### 👥 Customer Segmentation (K-Means)
- Automatic data cleaning and preprocessing
- Customer-level feature engineering:
  - Total spending
  - Number of transactions
  - Total quantity purchased
  - Average product price
  - Average spend per transaction
- Log transformation and standard scaling of features
- Configurable number of clusters
- Silhouette score to evaluate clustering quality
- PCA-based two-dimensional cluster visualization
- Downloadable clustered customer dataset

---

### 🛍️ Market Basket Analysis (Apriori)
- Invoice-level transaction generation
- One-hot encoding using TransactionEncoder
- Frequent itemset mining using the Apriori algorithm
- Association rule generation with:
  - Support
  - Confidence
  - Lift
- Interactive visualizations for interpretation
- Downloadable association rules
- Robust handling of categorical data for both real and sample datasets

---

## 🧰 Technology Stack
- 🐍 **Python**
- ⚡ **Streamlit**
- 📦 **Pandas**, **NumPy**
- 🤖 **Scikit-learn**
- 🧩 **MLxtend**
- 📊 **Plotly**

---

## 📂 Dataset Support

### 📥 Upload CSV Dataset
- Retail or transactional datasets
- Automatically detects common column names:
  - Customer ID
  - Invoice or Order ID
  - Product name
  - Quantity
  - Price

### 🧪 Built-in Sample Dataset
- Synthetic retail transaction data
- Useful for quick demo, testing, and evaluation
- No file upload required

---

## ⚙️ Application Workflow

### Customer Segmentation Flow
1. Data loading and cleaning
2. Automatic column detection
3. Customer-level feature aggregation
4. Log transformation and standard scaling
5. K-Means clustering
6. Silhouette score calculation
7. PCA-based visualization
8. Export of clustered customer data

### Market Basket Analysis Flow
1. Transaction creation from invoice-level data
2. One-hot encoding using TransactionEncoder
3. Apriori frequent itemset generation
4. Association rule mining
5. Visualization of itemsets and rules
6. Export of association rules

---

## 🛠️ Installation & Usage

### Step 1: Clone the Repository
```bash
git clone https://github.com/your-username/customer-segmentation-market-basket.git
cd customer-segmentation-market-basket

Step 2: Install Dependencies
pip install -r requirements.txt

Step 3: Run the Application
streamlit run streamlit_app.py

📄 requirements.txt
streamlit
pandas
numpy
scikit-learn
mlxtend
plotly

☁️ Deployment (Streamlit Cloud)

This application is fully compatible with Streamlit Cloud.

Deployment steps:

1.Push the project to GitHub

2.Go to https://streamlit.io/cloud

3.Select the repository

4.Set the main file as:

streamlit_app.py

5.Deploy


👤 Author

Muchinthala Vishnu Vardhan Naidu
B.Tech – Computer Science and Engineering


📜 License

This project is intended for educational and demonstration purposes.