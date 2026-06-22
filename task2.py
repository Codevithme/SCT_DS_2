import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("train.csv")

print("Shape:", df.shape)
print(df.columns)
print(df.info())
print(df.describe())
print(df.isnull().sum())

df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df = df.drop("Cabin", axis=1)

plt.figure(figsize=(8, 5))
plt.hist(df["Age"], bins=20, edgecolor="black")
plt.xlabel("Age")
plt.ylabel("Count")
plt.title("Age Distribution")
plt.savefig("age_distribution.png")
plt.close()

plt.figure(figsize=(6, 4))
df["Sex"].value_counts().plot(kind="bar")
plt.xlabel("Gender")
plt.ylabel("Count")
plt.title("Gender Distribution")
plt.savefig("gender_distribution.png")
plt.close()

plt.figure(figsize=(6, 4))
df["Survived"].value_counts().plot(kind="bar")
plt.xlabel("Survived")
plt.ylabel("Count")
plt.title("Survival Distribution")
plt.savefig("survival_distribution.png")
plt.close()

survival_gender = pd.crosstab(df["Sex"], df["Survived"])
survival_gender.plot(kind="bar")
plt.xlabel("Gender")
plt.ylabel("Count")
plt.title("Survival by Gender")
plt.savefig("survival_by_gender.png")
plt.close()

survival_class = pd.crosstab(df["Pclass"], df["Survived"])
survival_class.plot(kind="bar")
plt.xlabel("Passenger Class")
plt.ylabel("Count")
plt.title("Survival by Passenger Class")
plt.savefig("survival_by_class.png")
plt.close()

plt.figure(figsize=(8, 5))
plt.hist(df["Fare"], bins=20, edgecolor="black")
plt.xlabel("Fare")
plt.ylabel("Count")
plt.title("Fare Distribution")
plt.savefig("fare_distribution.png")
plt.close()

print("EDA completed")