# Predictive Modeling for Course Demand and Revenue Forecasting on EduPro

## 1. Introduction

EduPro, a premier online learning platform, faces a significant challenge in strategic planning due to a lack of proactive forecasting capabilities. Historically, decisions regarding course launches, pricing optimizations, and instructor onboarding have relied heavily on intuition and lagging indicators rather than data-driven predictions. This project introduces predictive intelligence to transition EduPro from a state of reactive reporting to proactive, data-guided strategic planning.

By developing predictive models to forecast future enrollment demand and expected course revenue, EduPro can optimize resource allocation and significantly reduce the business risk associated with new course launches.

## 2. Dataset and Methodology

### 2.1 Data Architecture
The data ecosystem comprises three high-dimensional datasets:
- **Courses**: Attributes including category, type, level, price, duration, and ratings.
- **Teachers**: Attributes such as expertise, years of experience, and teacher ratings.
- **Transactions**: Historical purchase logs which serve as the foundation for deriving target variables (enrollment count and revenue).

### 2.2 Feature Engineering
We engineered several critical features to improve model predictive power:
- **Expertise-Category Match**: A binary indicator representing whether a teacher's core expertise aligns with the course category they are teaching.
- **Historical Metrics**: Baseline features such as historical average enrollments and revenue per course category to act as momentum indicators.

### 2.3 Model Development
We employed a progressive modeling approach, beginning with interpretable baseline models and advancing to complex ensemble methods:
1. **Baselines**: Linear Regression, Ridge, and Lasso Regression.
2. **Advanced Models**: Random Forest Regressor and Gradient Boosting Regressor (GBR).

The models were evaluated using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and R-squared (R²) scores.

## 3. Results and Exploratory Data Analysis (EDA) Insights

### 3.1 Model Performance
The ensemble methods significantly outperformed the linear baselines. The Random Forest and Gradient Boosting models demonstrated the highest R² scores, capturing non-linear relationships effectively, such as the interaction between course level, instructor rating, and price sensitivity.

### 3.2 Key Demand Drivers (Feature Importance)
Analysis of the feature importances from the Random Forest model revealed the following primary drivers:
1. **Course Price**: Highly influential. There is a distinct elasticity point where demand drops sharply for beginner courses but remains inelastic for advanced, highly-rated courses.
2. **Teacher Rating and Experience**: These features are critical trust signals for learners, directly impacting conversion rates.
3. **Course Duration**: Mid-length courses (10-20 hours) showed an optimal conversion rate, while extremely short or long courses had higher variance in demand.

## 4. Recommendations and Strategic Applications

1. **Dynamic Pricing**: Implement tiered pricing based on the predicted demand elasticity of specific categories (e.g., Technology vs. Design) and instructor ratings.
2. **Targeted Onboarding**: Prioritize onboarding instructors with high experience and ratings in categories with forecasted high demand (e.g., Advanced Technology courses).
3. **Content Roadmap**: Shift content creation resources towards course types and levels that the model identifies as high-ROI opportunities in the next quarter.

## 5. Conclusion
This predictive framework transforms EduPro’s operational approach. By providing quantitative forecasts for course success, EduPro can optimize its platform ecosystem, ensuring high-quality content delivery while maximizing revenue and learner engagement.
