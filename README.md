# Customer Churn Prediction

This project uses the **Telecom Customer Churn Feature Engineering Dataset** created by Tassawar Abbas. The dataset contains approximately 1,200 customer records and includes demographic, behavioral, service usage, and customer feedback information.

### Dataset Features

* `signup_date`
* `age`
* `gender`
* `city`
* `education_level`
* `employment_status`
* `monthly_income`
* `monthly_bill`
* `internet_usage_gb`
* `call_minutes`
* `contract_type`
* `support_tickets`
* `customer_feedback`
* `churn` (target variable)

### Feature Engineering

The dataset does not provide a customer churn date, last activity date, or a predefined observation/reference date. Therefore, the latest value in the `signup_date` column was used as the reference date for tenure calculation.

Customer tenure was computed as:

```python
tenure_days = max(signup_date) - signup_date
```

This approach estimates how long each customer has been associated with the telecom service relative to the most recent customer record available in the dataset.

In addition, temporal features such as `signup_year` and `signup_month` were extracted from the `signup_date` column, and the original date column was removed after feature engineering.
