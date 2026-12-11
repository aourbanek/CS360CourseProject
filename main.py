import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
import seaborn as sns
sns.set_theme(rc={"figure.facecolor":"292d3e","xtick.color": "white","ytick.color": "white", "font.weight": "bold"})

# Dataset importing and basic cleanup
df = pd.read_csv("rotten_tomatoes_movies.csv")
df = df.drop(columns=["ratingContents","releaseDateTheaters","releaseDateStreaming","runtimeMinutes",
                      "originalLanguage","director","writer","boxOffice","distributor","soundMix"])
df = df[(df["audienceScore"] >= 0) & (df["tomatoMeter"] >= 0) & (df["rating"].notna())] # Only keeps rows with an audienceScore, tomatoMeter value, and content rating

# Genre cleanup
df["genre"] = df["genre"].str.replace("[,&]", " ", regex=True) # Converts any commas & ampersands in genre lists to spaces using regex
df["genre"] = df["genre"].str.split(" ")                       # Splits genre string into individual words (and extra spaces)
df["genre"] = df["genre"].str[0].astype(str)                   # Only keeps first genre and resets type to str instead of "object"
df = df[(df["genre"].notna()) & (df["genre"] != "Other")]      # No meaningful insight in my opinion from entries with nan and "Other" values for the genre
df["genre"] = df["genre"].replace("Gay", "Lgbtq+")             # "Combines" the "Gay" and "Lgbtq+" genres
print("Unique genres:", df["genre"].unique())

# Convert genres & ratings to DataFrames of dummy variables
dfEncodedGenres = pd.get_dummies(df["genre"])
dfEncodedRatings = pd.get_dummies(df["rating"])
dfEncodedCombined = pd.concat([dfEncodedGenres, dfEncodedRatings], axis=1)

# The central question for each row: is the audience score greater than the critic score? (Converted from T/F to 1/0)
df["audienceGreater"] = (df["audienceScore"] > df["tomatoMeter"]).astype(int)

Xsets = {
    "dfEncodedGenres": dfEncodedGenres,
    "dfEncodedRatings": dfEncodedRatings,
    "dfEncodedCombined": dfEncodedCombined
}

# Variable initialization for test statistic records
bestAccuracyValue  = 0
bestAccuracySet    = ""
bestPrecisionValue = 0
bestPrecisionSet   = ""
bestRecallValue    = 0
bestRecallSet      = ""

print("================================================================================")

for setName, setValue in Xsets.items():
    print(f"Test using {setName}")
    # Splitting dataset into training & test data
    X = setValue
    y = df.audienceGreater
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    print("DataFrame shapes for all movies, training movies, and testing movies:", df.shape, X_train.shape, X_test.shape)

    # Baselines
    print("Baseline fraction of most common value (critic reviews higher):", round((y_test == 1).mean(), 3))
    print("Higher audience reviews in the test set:", y_test.sum())

    # Logistic Regression pipeline
    logreg = make_pipeline(StandardScaler(), LogisticRegression())

    # 5-fold cross-validation scores
    logreg_cv = cross_val_score(logreg, X_train, y_train, cv=5, scoring="accuracy")
    print("Mean of cross-validation accuracy:", round(logreg_cv.mean(), 3))

    # Fitting the model to training data
    logreg.fit(X_train, y_train)

    # Predicting on the test data (plus related statistics & the saving of the best ones)
    y_pred = logreg.predict(X_test)

    accuracy = round(accuracy_score(y_test, y_pred), 3)
    if (accuracy > bestAccuracyValue):
        bestAccuracyValue = accuracy
        bestAccuracySet = setName
    print("Test Accuracy :", accuracy)

    precision = round(precision_score(y_test, y_pred), 3)
    if (precision > bestPrecisionValue):
        bestPrecisionValue = precision
        bestPrecisionSet = setName
    print("Test Precision:", precision)

    recall = round(recall_score(y_test, y_pred), 3)
    if (recall > bestRecallValue):
        bestRecallValue = recall
        bestRecallSet = setName
    print("Test Recall   :", recall)

    # Confusion matrix (adapted from "Regression Combined" course notes)
    # Next 2 lines are text version of data presented visually in Pyplot, commented out for better terminal readability
    # tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    # print("Correctly audience less:", tn, " Incorrectly audience greater:", fp, " Incorrectly audience less:", fn, " Correctly audience greater:", tp)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges", cbar=False,
                xticklabels=["audienceLess", "audienceGreater"], yticklabels=["audienceLess", "audienceGreater"])
    plt.title(f"logistic regression using {setName}", color="white", fontweight="bold") 
    plt.xlabel("predicted", color="white", fontweight="bold")
    plt.ylabel("actual", color="white", fontweight="bold")
    plt.show()

    print("========================================")

print("============================================================")
print("Set with best Accuracy :", bestAccuracySet, f"({bestAccuracyValue})")
print("Set with best Precision:", bestPrecisionSet, f"({bestPrecisionValue})")
print("Set with best Recall   :", bestRecallSet, f"({bestRecallValue})")