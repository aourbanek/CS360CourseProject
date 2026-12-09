import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, log_loss

# Dataset importing and basic cleanup
df = pd.read_csv("rotten_tomatoes_movies.csv")
df = df.drop(columns=["rating","ratingContents","releaseDateTheaters","releaseDateStreaming","runtimeMinutes",
                      "originalLanguage","director","writer","boxOffice","distributor","soundMix"])
df = df[(df["audienceScore"] >= 0) & (df["tomatoMeter"] >= 0)] # Only keeps rows with an audienceScore and tomatoMeter value

# Genre cleanup
df["genre"] = df["genre"].str.replace("[,&]", " ", regex=True) # Converts any commas & ampersands in genre lists to spaces using regex
df["genre"] = df["genre"].str.split(" ")                       # Splits genre string into individual words (and extra spaces)
df["genre"] = df["genre"].str[0].astype(str)                   # Only keeps first genre and resets type to str instead of "object"
df = df[(df["genre"].notna()) & (df["genre"] != "Other")]      # No meaningful insight in my opinion from entries with nan and "Other" values for the genre
df["genre"] = df["genre"].replace("Gay", "Lgbtq+")             # "Combines" the "Gay" and "Lgbtq+" genres
print("Unique genres:", df["genre"].unique())

# Convert genres to DataFrame of dummy variables
dfEncodedGenres = pd.get_dummies(df["genre"])

# The central question for each row: is the audience score greater than the critic score? (Converted from T/F to 1/0)
df["audienceGreater"] = (df["audienceScore"] > df["tomatoMeter"]).astype(int)

# Test outputs to verify successful cleanup
print(df.head())
# print(df.columns.tolist())

X = dfEncodedGenres
y = df.audienceGreater
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

print(df.shape, X_train.shape, X_test.shape)

print("Baseline fraction of critic reviews being higher:", round((y_test == 0).mean(), 3))
print("Higher audience reviews in the test set:", y_test.sum())

logreg = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_train, y_train)
y_pred = logreg.predict(X_test)
print("test accuracy:", round(accuracy_score(y_test, y_pred), 3))