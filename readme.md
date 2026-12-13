This is logistic regression model that predicts whether a customer will churn or not. Churn means they are likely to cancel their subscription or stop using the service.

The model is trained on a CSV file containing information about customer demographics, service usage, and churn status.
```json
{
  "customerid": "string",
  "gender": "string",
  "seniorcitizen": "integer",
  "partner": "string",
  "dependents": "string",
  "tenure": "integer",
  "phoneservice": "string",
  "multiplelines": "string",
  "internetservice": "string",
  "onlinesecurity": "string",
  "onlinebackup": "string",
  "deviceprotection": "string",
  "techsupport": "string",
  "streamingtv": "string",
  "streamingmovies": "string",
  "contract": "string",
  "paperlessbilling": "string",
  "paymentmethod": "string",
  "monthlycharges": "number",
  "totalcharges": "number"
}
```

### Data prep
It was relatively clean and the only big change I did was replacing the null values in the total charges column with 0 (these were customers who had just joined. Their tenure was 0)

I used risk ratio and the mutual information score to find the features that had an effect on churn for the categorical features. I used the Pearson correlation coefficient on the numerical features.

#### Risk ratio
= group churn/global churn
A feature like gender did not have an effect on churn. However, customers with fiber optic (under internet service), those on a month to month contract and those who use electronic check have the highest risk among their groups

The downside of using the risk ratio however, is that it gives you the relationship within a group. For example, it can tell you customers with fiber optic have a higher risk of churning that those without but it can't show you how the risks between different features. It works within groups in a feature.

#### Mutal information score
The mutual information score is a better tool for cat feature to cat feature comparison. It measures how closely related the feature is to the target. Contract, onlinesecurity and techsupport are the most important features while multiplelines, gender and phoneservice tell us almost nothing about churn.

#### Pearson correlation coefficient
The pearson correlation coeffiecient tells you how strongly two variables depend on each other.
The sign is the direction.
low - 0-0.2
medium - 0.2 - 0.5
strong - 0.5 - 1.0

Tenure had the highest correlation with churn.

### Model decisions
I built two models:
* One with all the features
* Another one without gender and phone service.
I wanted to see if I could improve the models performance by removing features that might be introducing noise.

I used the auc score to evaluate the models.
### Results
The model with all the features had an auc score of 0.842 while the one without gender and phone service had a score of 0.71. Given that the ideal model would have a score of 1, the all feature model is the model to beat.

I also tried letting the model select the features using L1 regularization. The improvements were dismal. The model without regularization only reduced the auc score of the best model by -000068.

| alpha  | mean_auc | auc_diff  |
| ------ | -------- | --------- |
| 0.100  | 0.846391 | 0.000000  |
| 0.010  | 0.846327 | -0.000065 |
| 0.000  | 0.846324 | -0.000068 |
| 0.001  | 0.846304 | -0.000087 |
| 1.000  | 0.846201 | -0.000191 |
| 10.000 | 0.845486 | -0.000905 |

I used the non-regularized model for the final model. It's the simplest and has an acceptable score.

### Saving, serving, and containerizing the model
I saved the model using pickle, created a `post` endpoint to serve it then containerized the application with Docker. It's hosted on AWS Beanstalk.













