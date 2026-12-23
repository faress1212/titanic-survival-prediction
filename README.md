# Titanic Survival Prediction

The classic Titanic project, done my way: predict whether a passenger survived based on class, gender, age, and family size.

## What I did

- Cleaned the data and handled missing values, especially in the age column.
- Explored which features actually relate to survival.
- Did some feature engineering, like family size from siblings/spouses and parents/children.
- Trained and compared 4 classification models.

## How to run

```bash
pip install -r requirements.txt
python main.py
```

## What I learned

Titanic is a good project for learning feature engineering. The raw columns are not enough; things like family size and title extracted from the name carry real signal. It also taught me that missing values need a decision, not just dropping rows.
