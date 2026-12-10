# CS360CourseProject

Info about/code for my course project in Bradley University's CS 360 Fundamentals of Data Science course. [BU CS Department Course Catalog](https://catalog.bradley.edu/undergraduate/course-descriptions/cs/)

## Project Overview from Course Material

> This semester-long project is your opportunity to apply everything you’ve learned in a way that produces something portfolio; something you’d be proud to show to an employer or grad school. You’ll choose your own dataset, apply an appropriate combination of data cleaning, exploration, modeling, and interpretation techniques, and present your results during our final-exam slot.

## Dataset

I have chose this dataset from [Kaggle](https://www.kaggle.com/datasets/) for use in the project:
[🎬 Massive Rotten Tomatoes Movies & Reviews](https://www.kaggle.com/datasets/andrezaza/clapper-massive-rotten-tomatoes-movies-and-reviews?select=rotten_tomatoes_movies.csv)

This is a considerably large dataset (~1,400,000 rows), though it becomes much smaller after some data cleanup (only ~9,000 rows).

## The original conceptual plan (before any coding successes/failures)

The plan description I originally had here, verbatim (i.e. it is no longer "current" despite the literal text).
> The current plan is to group movies by their genres, compare statistics of the critic and audience reviews within that genre, and train a prediction model to answer how a new movie in a given genre might be rated by critics given its audience review, or vice versa?
>
> 1. Group movies by genre
> 2. Compare audience & critic reviews for every movie in genre training data
> 3. "Is audience review > critic review" is boolean, can be used to generate probability to validate against test data

## The true form of the project (what actually happens with this code)

The current working form of the project is largely the same in its concept, with some advancements.

0. Data cleanup
   1. Removing movies that had null genres or ratings
   2. Reducing each movie's genres to the first one listed (if there were multiple to begin with)
   3. One genre was renamed since it could be reasonably included with another (see code comments)
1. Collect *two* data points about each movie (these, alone and in combination as described below, form the dataset's "X"):
   1. The movie's \[one remaining\] genre
   2. The movie's FCC or MPAA rating (TV-MA, PG-13, etc.)
2. Compare each's movie's two review values (this is the dataset's "y")
   1. The boolean result of "is the audience score greater than the critic score?"

Then, the following process is followed three times with different sets of values for X: only the genres, only the ratings, and both.

1. Split the working dataset into training data and test data (70/30 split)
2. Record a baseline "prediction" of the most common y value (the same for each version of X since the list of movies is not changing)
3. Create a Logistic Regression model pipeline and run 5-fold cross-validation on it
4. Fit the model to the training data and then use it to make predictions on the test data
5. Get statistics for accuracy, precision, and recall
   1. Which set of X had the best value for each of these stats is recorded over the three runs
6. Create a confusion matrix for the results

## Instructions to run locally

1. Clone the repository to a local folder
2. In that folder, create a Python virtual environment using your IDE or by running `python -m venv .venv` in a Terminal within that folder
3. In the same Terminal, run `python -m pip install -r requirements.txt` to install the packages this project uses
4. Run main.py
   1. This will create outputs in the Terminal and should create a separate window for the confusion matrix, per data analysis (each matrix window will have to be closed before the code can continue)

## Collaborators

- [aourbanek](https://github.com/aourbanek/) - Repository owner, code writer
- [DaveBrennanBradley](https://github.com/DaveBrennanBradley) - BU Course Instructor

## AI Disclosure

When making Google searches for various Python coding questions (for example, how to get the name of a DataFrame object and use it in a print()), Google's AI Overview results often had the information I was looking for. Towards the end of development, I gave some portions of the code to ChatGPT to get an additional check on if my methodology was sound.
No novel code was ever pasted directly into the project, though some more basic snippets were taken. For example, all the code for the actual data science is original or adapted from course notes, but there's very little room for variance between a simple dictionary I could make versus one AI could make.
No AI software/model/agent/etc. has seen or directly been connected to this repository/codebase.
